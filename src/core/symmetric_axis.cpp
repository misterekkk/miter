// Symmetric trees: axis-aligned and categorical histograms and split scans.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
#include <arm_neon.h>
#endif

#include "core/categorical.hpp"
#include "core/rng.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "util/fast_div.hpp"
#include "util/threading.hpp"

namespace miter::sym_detail {

namespace {

struct CatGroup {
    double g = 0.0;
    double h = 0.0;
    double score = 0.0;
    std::int32_t c = 0;
    std::int16_t bin = -1;
};

void build_axis_hist_feat(const std::uint8_t* col, const std::uint32_t* leaf_rows, std::size_t r0,
                          std::size_t r1, bool is_contiguous, const std::uint8_t* leaf_ids,
                          std::size_t stride, const float* g_seq, const float* h_seq,
                          HistBin* hist_out) noexcept {
    if (is_contiguous) {
        std::size_t t = r0;
        for (; t + 4U <= r1; t += 4U) {
            const std::size_t idx0 = static_cast<std::size_t>(leaf_ids[t]) * stride + col[t];
            const std::size_t idx1 =
                static_cast<std::size_t>(leaf_ids[t + 1U]) * stride + col[t + 1U];
            const std::size_t idx2 =
                static_cast<std::size_t>(leaf_ids[t + 2U]) * stride + col[t + 2U];
            const std::size_t idx3 =
                static_cast<std::size_t>(leaf_ids[t + 3U]) * stride + col[t + 3U];
            hist_out[idx0].g += static_cast<double>(g_seq[t]);
            hist_out[idx0].h += static_cast<double>(h_seq[t]);
            hist_out[idx0].c += 1;
            hist_out[idx1].g += static_cast<double>(g_seq[t + 1U]);
            hist_out[idx1].h += static_cast<double>(h_seq[t + 1U]);
            hist_out[idx1].c += 1;
            hist_out[idx2].g += static_cast<double>(g_seq[t + 2U]);
            hist_out[idx2].h += static_cast<double>(h_seq[t + 2U]);
            hist_out[idx2].c += 1;
            hist_out[idx3].g += static_cast<double>(g_seq[t + 3U]);
            hist_out[idx3].h += static_cast<double>(h_seq[t + 3U]);
            hist_out[idx3].c += 1;
        }
        for (; t < r1; ++t) {
            const std::size_t idx = static_cast<std::size_t>(leaf_ids[t]) * stride + col[t];
            hist_out[idx].g += static_cast<double>(g_seq[t]);
            hist_out[idx].h += static_cast<double>(h_seq[t]);
            hist_out[idx].c += 1;
        }
    } else {
        std::size_t t = r0;
        for (; t + 4U <= r1; t += 4U) {
            const std::size_t idx0 =
                static_cast<std::size_t>(leaf_ids[t]) * stride + col[leaf_rows[t]];
            const std::size_t idx1 =
                static_cast<std::size_t>(leaf_ids[t + 1U]) * stride + col[leaf_rows[t + 1U]];
            const std::size_t idx2 =
                static_cast<std::size_t>(leaf_ids[t + 2U]) * stride + col[leaf_rows[t + 2U]];
            const std::size_t idx3 =
                static_cast<std::size_t>(leaf_ids[t + 3U]) * stride + col[leaf_rows[t + 3U]];
            hist_out[idx0].g += static_cast<double>(g_seq[t]);
            hist_out[idx0].h += static_cast<double>(h_seq[t]);
            hist_out[idx0].c += 1;
            hist_out[idx1].g += static_cast<double>(g_seq[t + 1U]);
            hist_out[idx1].h += static_cast<double>(h_seq[t + 1U]);
            hist_out[idx1].c += 1;
            hist_out[idx2].g += static_cast<double>(g_seq[t + 2U]);
            hist_out[idx2].h += static_cast<double>(h_seq[t + 2U]);
            hist_out[idx2].c += 1;
            hist_out[idx3].g += static_cast<double>(g_seq[t + 3U]);
            hist_out[idx3].h += static_cast<double>(h_seq[t + 3U]);
            hist_out[idx3].c += 1;
        }
        for (; t < r1; ++t) {
            const std::size_t idx =
                static_cast<std::size_t>(leaf_ids[t]) * stride + col[leaf_rows[t]];
            hist_out[idx].g += static_cast<double>(g_seq[t]);
            hist_out[idx].h += static_cast<double>(h_seq[t]);
            hist_out[idx].c += 1;
        }
    }
}

void build_axis_hist_small_pairs(const std::uint8_t* col, const std::uint32_t* small_rows,
                                 const std::uint8_t* small_pairs, const float* small_g,
                                 const float* small_h, std::size_t s0, std::size_t s1,
                                 std::size_t stride, HistBin* small_hist_out) noexcept {
    std::size_t s = s0;
    for (; s + 4U <= s1; s += 4U) {
        const std::size_t idx0 =
            static_cast<std::size_t>(small_pairs[s]) * stride + col[small_rows[s]];
        const std::size_t idx1 =
            static_cast<std::size_t>(small_pairs[s + 1U]) * stride + col[small_rows[s + 1U]];
        const std::size_t idx2 =
            static_cast<std::size_t>(small_pairs[s + 2U]) * stride + col[small_rows[s + 2U]];
        const std::size_t idx3 =
            static_cast<std::size_t>(small_pairs[s + 3U]) * stride + col[small_rows[s + 3U]];
        small_hist_out[idx0].g += static_cast<double>(small_g[s]);
        small_hist_out[idx0].h += static_cast<double>(small_h[s]);
        small_hist_out[idx0].c += 1;
        small_hist_out[idx1].g += static_cast<double>(small_g[s + 1U]);
        small_hist_out[idx1].h += static_cast<double>(small_h[s + 1U]);
        small_hist_out[idx1].c += 1;
        small_hist_out[idx2].g += static_cast<double>(small_g[s + 2U]);
        small_hist_out[idx2].h += static_cast<double>(small_h[s + 2U]);
        small_hist_out[idx2].c += 1;
        small_hist_out[idx3].g += static_cast<double>(small_g[s + 3U]);
        small_hist_out[idx3].h += static_cast<double>(small_h[s + 3U]);
        small_hist_out[idx3].c += 1;
    }
    for (; s < s1; ++s) {
        const std::size_t idx =
            static_cast<std::size_t>(small_pairs[s]) * stride + col[small_rows[s]];
        small_hist_out[idx].g += static_cast<double>(small_g[s]);
        small_hist_out[idx].h += static_cast<double>(small_h[s]);
        small_hist_out[idx].c += 1;
    }
}

// G features' histograms in one sweep over the rows (or the small-child rows): each histogram is
// filled in the same row order as build_axis_hist_feat / build_axis_hist_small_pairs, so the sums
// are identical; the G independent read-modify-write chains overlap.
template <std::size_t G, bool UnitH>
void build_axis_hist_multi(const std::uint8_t* const* cols, const std::uint32_t* leaf_rows,
                           std::size_t n_root, bool is_contiguous, const std::uint8_t* leaf_ids,
                           const std::size_t* strides, const float* g_seq, const float* h_seq,
                           std::size_t n_leaves, HistBin* const* hists) noexcept {
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : leaf_rows[t];
        const std::size_t l = leaf_ids[t];
        const double gv = static_cast<double>(g_seq[t]);
        if constexpr (UnitH) {
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBin& dst = hists[gi][l * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.c += 1;
            }
        } else {
            const double hv = static_cast<double>(h_seq[t]);
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBin& dst = hists[gi][l * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.h += hv;
                dst.c += 1;
            }
        }
    }
    if constexpr (UnitH) {
        for (std::size_t gi = 0; gi < G; ++gi) {
            const std::size_t elems = n_leaves * strides[gi];
            HistBin* dst = hists[gi];
            for (std::size_t b = 0; b < elems; ++b) {
                dst[b].h = static_cast<double>(dst[b].c);
            }
        }
    }
}

template <std::size_t G, bool UnitH>
void build_axis_hist_small_pairs_multi(const std::uint8_t* const* cols,
                                       const std::uint32_t* small_rows,
                                       const std::uint8_t* small_pairs, const float* small_g,
                                       const float* small_h, std::size_t n_small,
                                       std::size_t n_pairs, const std::size_t* strides,
                                       HistBin* const* hists) noexcept {
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = small_rows[s];
        const std::size_t pr = small_pairs[s];
        const double gv = static_cast<double>(small_g[s]);
        if constexpr (UnitH) {
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBin& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.c += 1;
            }
        } else {
            const double hv = static_cast<double>(small_h[s]);
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBin& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.h += hv;
                dst.c += 1;
            }
        }
    }
    if constexpr (UnitH) {
        for (std::size_t gi = 0; gi < G; ++gi) {
            const std::size_t elems = n_pairs * strides[gi];
            HistBin* dst = hists[gi];
            for (std::size_t b = 0; b < elems; ++b) {
                dst[b].h = static_cast<double>(dst[b].c);
            }
        }
    }
}

// Integer twins of build_axis_hist_multi / build_axis_hist_small_pairs_multi (MITER_EXP_QHIST):
// the same rows in the same order, each adding its packed word (gradient level, hessian level, 1)
// to one 64-bit bin.
template <std::size_t G>
void qbuild_axis_hist_multi(const std::uint8_t* const* cols, const std::uint32_t* leaf_rows,
                            std::size_t n_root, bool is_contiguous, const std::uint8_t* leaf_ids,
                            const std::size_t* strides, const std::uint64_t* qw,
                            QBin* const* hists) noexcept {
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : leaf_rows[t];
        const std::size_t l = leaf_ids[t];
        const std::uint64_t w = qw[t];
        for (std::size_t gi = 0; gi < G; ++gi) {
            // cols[0..G) are set: the dispatch picks G == the group's feature count.
            // NOLINTNEXTLINE(clang-analyzer-core.NullDereference)
            hists[gi][l * strides[gi] + cols[gi][r]] += w;
        }
    }
}

template <std::size_t G>
void qbuild_axis_hist_small_pairs_multi(const std::uint8_t* const* cols,
                                        const std::uint32_t* small_rows,
                                        const std::uint8_t* small_pairs, const std::uint64_t* qw,
                                        std::size_t n_small, const std::size_t* strides,
                                        QBin* const* hists) noexcept {
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = small_rows[s];
        const std::size_t pr = small_pairs[s];
        const std::uint64_t w = qw[s];
        for (std::size_t gi = 0; gi < G; ++gi) {
            hists[gi][pr * strides[gi] + cols[gi][r]] += w;
        }
    }
}

void qbuild_group_dispatch(std::size_t n_feat, bool small, const std::uint8_t* const* cols,
                           const std::uint32_t* rows, std::size_t n, bool is_contiguous,
                           const std::uint8_t* ids, const std::size_t* strides,
                           const std::uint64_t* qw, QBin* const* hists) noexcept {
    if (small) {
        switch (n_feat) {
        case 4U:
            qbuild_axis_hist_small_pairs_multi<4U>(cols, rows, ids, qw, n, strides, hists);
            break;
        case 3U:
            qbuild_axis_hist_small_pairs_multi<3U>(cols, rows, ids, qw, n, strides, hists);
            break;
        case 2U:
            qbuild_axis_hist_small_pairs_multi<2U>(cols, rows, ids, qw, n, strides, hists);
            break;
        default:
            qbuild_axis_hist_small_pairs_multi<1U>(cols, rows, ids, qw, n, strides, hists);
            break;
        }
        return;
    }
    switch (n_feat) {
    case 4U:
        qbuild_axis_hist_multi<4U>(cols, rows, n, is_contiguous, ids, strides, qw, hists);
        break;
    case 3U:
        qbuild_axis_hist_multi<3U>(cols, rows, n, is_contiguous, ids, strides, qw, hists);
        break;
    case 2U:
        qbuild_axis_hist_multi<2U>(cols, rows, n, is_contiguous, ids, strides, qw, hists);
        break;
    default:
        qbuild_axis_hist_multi<1U>(cols, rows, n, is_contiguous, ids, strides, qw, hists);
        break;
    }
}

// The small child's rows of [r0, r1) written to [pos, end) of the small-row buffers, in row order.
// Branch-free: every row is written at pos and pos advances only for the kept ones, so the next
// row overwrites a rejected one. The loop stops once [pos, end) is full, so a chunk never writes
// into the next chunk's range.
void compact_small_chunk(const std::uint8_t* leaf_ids, const std::uint32_t* rows,
                         bool is_contiguous, const float* g_seq, const float* h_seq,
                         const std::uint8_t* small_bit, std::size_t r0, std::size_t r1,
                         std::size_t pos, std::size_t end, SymmetricWorkspace& sym) noexcept {
    std::uint32_t* s_rows = sym.small_rows.data();
    std::uint8_t* s_pairs = sym.small_pairs.data();
    float* s_g = sym.small_g.data();
    float* s_h = sym.small_h.data();
    const bool q = sym.q_int;
    std::uint64_t* s_qw = q ? sym.small_qw.data() : nullptr;
    const std::uint64_t* qw = q ? sym.q_w.data() : nullptr;
    for (std::size_t t = r0; t < r1 && pos < end; ++t) {
        const std::uint8_t l = leaf_ids[t];
        s_rows[pos] = is_contiguous ? static_cast<std::uint32_t>(t) : rows[t];
        s_pairs[pos] = static_cast<std::uint8_t>(l >> 1U);
        s_g[pos] = g_seq[t];
        s_h[pos] = h_seq[t];
        if (q) {
            s_qw[pos] = qw[t];
        }
        pos += static_cast<std::size_t>((l & 1U) == small_bit[l >> 1U]);
    }
}

} // namespace

void qreconstruct_from_small(QBin* hist_f, const QBin* prev_f, const std::uint8_t* small_bit,
                             std::size_t n_pairs, std::size_t stride,
                             const std::int32_t* leaf_c) noexcept {
    for (std::size_t p = n_pairs; p > 0U; --p) {
        const std::size_t pp = p - 1U;
        const std::size_t sb = small_bit[pp];
        const std::size_t small_l = 2U * pp + sb;
        const std::size_t large_l = 2U * pp + (1U - sb);
        if (leaf_c != nullptr && leaf_c[small_l] == 0) {
            if (leaf_c[large_l] > 0) {
                std::memcpy(static_cast<void*>(hist_f + large_l * stride),
                            static_cast<const void*>(prev_f + pp * stride), stride * sizeof(QBin));
            }
            continue;
        }
        const QBin* src_small = hist_f + pp * stride;
        const QBin* __restrict src_prev = prev_f + pp * stride;
        QBin* dst_small = hist_f + small_l * stride;
        QBin* __restrict dst_large = hist_f + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const QBin sh = src_small[b];
            const QBin ph = src_prev[b];
            dst_small[b] = sh;
            dst_large[b] = ph - sh; // every field of the large child is >= 0: no borrow
        }
    }
}

void reconstruct_sym_hist_from_small(HistBin* hist_f, const HistBin* prev_f,
                                     const std::uint8_t* small_bit, std::size_t n_pairs,
                                     std::size_t stride, const std::int32_t* leaf_c) noexcept {
    // Reconstruct right-to-left so in-place writes to 2*p / 2*p+1 never clobber unprocessed pairs.
    for (std::size_t p = n_pairs; p > 0U; --p) {
        const std::size_t pp = p - 1U;
        const std::size_t sb = small_bit[pp];
        const std::size_t small_l = 2U * pp + sb;
        const std::size_t large_l = 2U * pp + (1U - sb);
        if (leaf_c != nullptr && leaf_c[small_l] == 0) {
            if (leaf_c[large_l] > 0) {
                std::memcpy(static_cast<void*>(hist_f + large_l * stride),
                            static_cast<const void*>(prev_f + pp * stride),
                            stride * sizeof(HistBin));
            }
            continue;
        }
        const HistBin* src_small = hist_f + pp * stride;
        const HistBin* __restrict src_prev = prev_f + pp * stride;
        HistBin* dst_small = hist_f + small_l * stride;
        HistBin* __restrict dst_large = hist_f + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const HistBin sh = src_small[b];
            const HistBin ph = src_prev[b];
            dst_small[b] = sh;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
            const float64x2_t vsh = vld1q_f64(&sh.g);
            const float64x2_t vph = vld1q_f64(&ph.g);
            vst1q_f64(&dst_large[b].g, vsubq_f64(vph, vsh));
            dst_large[b].c = ph.c - sh.c;
#else
            dst_large[b] = HistBin{ph.g - sh.g, ph.h - sh.h, ph.c - sh.c};
#endif
        }
    }
}

AxisSplitCandidate scan_sym_axis_feature(const Dataset& ds, std::uint32_t f, std::uint16_t nb,
                                         bool has_nan, std::size_t n_leaves, const HistBin* fh,
                                         const double* leaf_g, const double* leaf_h,
                                         const std::int32_t* leaf_c, const double* parent_score,
                                         double total_h, double lam, double min_h,
                                         std::int32_t min_c, double min_gain, const Params& params,
                                         std::size_t tree_index, int level,
                                         double gain_floor) noexcept {
    AxisSplitCandidate cand;
    if (nb < 2U && !has_nan) {
        return cand;
    }
    const std::size_t stride = static_cast<std::size_t>(nb) + (has_nan ? 1U : 0U);
    const auto& edges = ds.binner(f).edges;

    std::int32_t total_c_nan = 0;
    if (has_nan) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (leaf_c[l] > 0) {
                total_c_nan += fh[l * stride + nb].c;
            }
        }
    }
    const bool active_nan = has_nan && (total_c_nan > 0);
    if (nb < 2U && !active_nan) {
        return cand;
    }
    if (static_cast<std::size_t>(nb) > SymScanAccum::kMaxBins - 1U) {
        return cand;
    }

    const std::size_t T = (nb > 0U) ? static_cast<std::size_t>(nb - 1U) : 0U;
    SymScanAccum acc;
    acc.run(fh, stride, n_leaves, T, nb, active_nan, leaf_g, leaf_h, leaf_c, parent_score, lam,
            min_h, min_c);

    if (params.extra_trees) {
        struct Pos {
            double gain;
            std::uint16_t bin;
            bool nan_left;
            bool final_nan;
        };
        std::array<Pos, 257> pos{};
        std::size_t nv = 0U;
        if (!active_nan) {
            double cum_hl = 0.0;
            for (std::uint16_t b = 0; b + 1U < nb; ++b) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        cum_hl += fh[l * stride + b].h;
                    }
                }
                if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain) {
                    pos[nv++] = Pos{acc.totB[b], b, (cum_hl >= (total_h - cum_hl)), false};
                }
            }
        } else {
            for (std::uint16_t b = 0; b + 1U < nb; ++b) {
                const bool ok_a = !acc.badA[b] && acc.anyA[b] && acc.totA[b] > min_gain;
                const bool ok_b = !acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain;
                if (ok_a && (!ok_b || acc.totA[b] >= acc.totB[b])) {
                    pos[nv++] = Pos{acc.totA[b], b, true, false};
                } else if (ok_b) {
                    pos[nv++] = Pos{acc.totB[b], b, false, false};
                }
            }
            if (nb >= 1U && !acc.badB[T] && acc.anyB[T] && acc.totB[T] > min_gain) {
                pos[nv++] = Pos{acc.totB[T], static_cast<std::uint16_t>(T), false, true};
            }
        }
        if (nv == 0U) {
            return cand;
        }
        CounterRng rng(params.random_state, static_cast<std::uint64_t>(tree_index),
                       static_cast<std::uint64_t>(level), static_cast<std::uint64_t>(f),
                       kPurposeExtraTrees);
        const Pos& chosen = pos[static_cast<std::size_t>(rng.next_u64() % nv)];
        cand.gain = chosen.gain;
        cand.feature = f;
        cand.bin_idx = static_cast<std::uint8_t>(chosen.bin);
        cand.threshold_u16 = chosen.final_nan ? kQ16NanCode : edges[chosen.bin];
        cand.nan_go_left = chosen.nan_left;
        cand.valid = true;
        return cand;
    }

    if (!active_nan) {
        int best_b = -1;
        for (std::uint16_t b = 0; b + 1U < nb; ++b) {
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > cand.gain) {
                cand.gain = acc.totB[b];
                cand.feature = f;
                cand.bin_idx = static_cast<std::uint8_t>(b);
                cand.threshold_u16 = edges[b];
                cand.valid = true;
                best_b = static_cast<int>(b);
            }
        }
        if (best_b >= 0 && cand.gain > gain_floor) {
            double cum_hl = 0.0;
            for (int b = 0; b <= best_b; ++b) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        const double hv = fh[l * stride + static_cast<std::size_t>(b)].h;
                        if (hv != 0.0) {
                            cum_hl += hv;
                        }
                    }
                }
            }
            cand.nan_go_left = (cum_hl >= (total_h - cum_hl));
        }
    } else {
        for (std::uint16_t b = 0; b + 1U < nb; ++b) {
            if (!acc.badA[b] && acc.anyA[b] && acc.totA[b] > min_gain && acc.totA[b] > cand.gain) {
                cand.gain = acc.totA[b];
                cand.feature = f;
                cand.bin_idx = static_cast<std::uint8_t>(b);
                cand.threshold_u16 = edges[b];
                cand.nan_go_left = true;
                cand.valid = true;
            }
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > cand.gain) {
                cand.gain = acc.totB[b];
                cand.feature = f;
                cand.bin_idx = static_cast<std::uint8_t>(b);
                cand.threshold_u16 = edges[b];
                cand.nan_go_left = false;
                cand.valid = true;
            }
        }
        if (nb >= 1U && !acc.badB[T] && acc.anyB[T] && acc.totB[T] > min_gain &&
            acc.totB[T] > cand.gain) {
            cand.gain = acc.totB[T];
            cand.feature = f;
            cand.bin_idx = static_cast<std::uint8_t>(T);
            cand.threshold_u16 = kQ16NanCode;
            cand.nan_go_left = false;
            cand.valid = true;
        }
    }
    return cand;
}

CatSplitCandidate scan_sym_cat_feature(std::uint32_t f, std::uint16_t nb, std::size_t n_leaves,
                                       const HistBin* fh, const double* leaf_g,
                                       const double* leaf_h, const std::int32_t* leaf_c,
                                       double total_h, double lam, double min_h, std::int32_t min_c,
                                       double min_gain, const Params& params) noexcept {
    CatSplitCandidate cand;
    double tot_g[256] = {};
    double tot_h[256] = {};
    std::int32_t tot_c[256] = {};
    int n_used = 0;
    for (std::uint16_t b = 0; b < nb; ++b) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (leaf_c[l] <= 0) {
                continue;
            }
            const HistBin& hb = fh[l * nb + b];
            tot_g[b] += hb.g;
            tot_h[b] += hb.h;
            tot_c[b] += hb.c;
        }
        if (tot_c[b] > 0) {
            ++n_used;
        }
    }
    if (n_used < 2) {
        return cand;
    }

    if (n_used <= params.max_cat_to_onehot) {
        double pscore[kSymMaxLeaves] = {};
        for (std::size_t l = 0; l < n_leaves; ++l) {
            pscore[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0)
                            ? (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam)
                            : 0.0;
        }
        double gl[kSymMaxLeaves];
        double hl[kSymMaxLeaves];
        std::int32_t cl[kSymMaxLeaves];
        std::int32_t best_b = -1;
        double best_hl = 0.0;
        for (std::uint16_t b = 0; b < nb; ++b) {
            if (tot_c[b] <= 0) {
                continue;
            }
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (leaf_c[l] > 0) {
                    const HistBin& hb = fh[l * nb + b];
                    gl[l] = hb.g;
                    hl[l] = hb.h;
                    cl[l] = hb.c;
                } else {
                    gl[l] = 0.0;
                    hl[l] = 0.0;
                    cl[l] = 0;
                }
            }
            double gain = 0.0;
            if (eval_multi_leaf_gain(gl, hl, cl, leaf_g, leaf_h, leaf_c, pscore, n_leaves, lam,
                                     min_h, min_c, min_gain, gain) &&
                gain > cand.gain) {
                cand.gain = gain;
                best_b = static_cast<std::int32_t>(b);
                best_hl = tot_h[b];
            }
        }
        if (best_b >= 0) {
            cand.feature = f;
            cand.default_go_left = (best_hl >= (total_h - best_hl));
            cand.left_bitset = CatBitset{};
            for (std::uint16_t b = 0; b < nb; ++b) {
                if (static_cast<std::int32_t>(b) == best_b ||
                    (tot_c[b] <= 0 && cand.default_go_left)) {
                    cat_bitset_set(cand.left_bitset, static_cast<std::uint8_t>(b));
                }
            }
            cand.valid = true;
        }
        return cand;
    }

    CatGroup groups[256];
    int n_groups = 0;
    std::int32_t rare_c = 0;
    double rare_g = 0.0;
    double rare_h = 0.0;
    const std::int32_t min_grp = std::max(params.min_data_per_group, 1);

    for (std::uint16_t b = 0; b < nb; ++b) {
        if (tot_c[b] <= 0) {
            continue;
        }
        if (tot_c[b] >= min_grp) {
            groups[n_groups++] =
                CatGroup{tot_g[b], tot_h[b], 0.0, tot_c[b], static_cast<std::int16_t>(b)};
        } else {
            rare_g += tot_g[b];
            rare_h += tot_h[b];
            rare_c += tot_c[b];
        }
    }
    if (rare_c > 0) {
        groups[n_groups++] = CatGroup{rare_g, rare_h, 0.0, rare_c, -1};
    }
    if (n_groups < 2) {
        return cand;
    }

    const double smooth = params.cat_smooth;
    for (int q = 0; q < n_groups; ++q) {
        const double denom = groups[q].h + smooth;
        groups[q].score = (denom > 0.0) ? (groups[q].g / denom) : 0.0;
    }
    std::sort(groups, groups + n_groups, [](const CatGroup& a, const CatGroup& b) {
        if (a.score != b.score) {
            return a.score < b.score;
        }
        return a.bin < b.bin;
    });

    const double lam2 = lam + params.cat_l2;
    double pscore2[kSymMaxLeaves] = {};
    for (std::size_t l = 0; l < n_leaves; ++l) {
        pscore2[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam2) > 0.0)
                         ? (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam2)
                         : 0.0;
    }

    const int lim = std::min(std::max(params.max_cat_threshold, 1), n_groups - 1);
    int best_dir = -1;
    int best_t = 0;
    double best_hl = 0.0;

    for (int dir = 0; dir < 2; ++dir) {
        double gl[kSymMaxLeaves] = {};
        double hl[kSymMaxLeaves] = {};
        std::int32_t cl[kSymMaxLeaves] = {};
        double cum_hl = 0.0;
        for (int t = 1; t <= lim; ++t) {
            const int q = (dir == 0) ? (t - 1) : (n_groups - t);
            const std::int16_t bin = groups[q].bin;
            if (bin >= 0) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        const HistBin& hb = fh[l * nb + static_cast<std::size_t>(bin)];
                        gl[l] += hb.g;
                        hl[l] += hb.h;
                        cl[l] += hb.c;
                    }
                }
                cum_hl += groups[q].h;
            } else {
                for (std::uint16_t b = 0; b < nb; ++b) {
                    if (tot_c[b] > 0 && tot_c[b] < min_grp) {
                        for (std::size_t l = 0; l < n_leaves; ++l) {
                            if (leaf_c[l] > 0) {
                                const HistBin& hb = fh[l * nb + b];
                                gl[l] += hb.g;
                                hl[l] += hb.h;
                                cl[l] += hb.c;
                            }
                        }
                    }
                }
                cum_hl += rare_h;
            }
            double gain = 0.0;
            if (eval_multi_leaf_gain(gl, hl, cl, leaf_g, leaf_h, leaf_c, pscore2, n_leaves, lam2,
                                     min_h, min_c, min_gain, gain) &&
                gain > cand.gain) {
                cand.gain = gain;
                best_dir = dir;
                best_t = t;
                best_hl = cum_hl;
            }
        }
    }

    if (best_dir >= 0) {
        cand.feature = f;
        cand.default_go_left = (best_hl >= (total_h - best_hl));
        cand.left_bitset = CatBitset{};
        bool rare_left = false;
        for (int t = 1; t <= best_t; ++t) {
            const int q = (best_dir == 0) ? (t - 1) : (n_groups - t);
            if (groups[q].bin < 0) {
                rare_left = true;
            } else {
                cat_bitset_set(cand.left_bitset, static_cast<std::uint8_t>(groups[q].bin));
            }
        }
        for (std::uint16_t b = 0; b < nb; ++b) {
            if ((tot_c[b] <= 0 && cand.default_go_left) ||
                (tot_c[b] > 0 && tot_c[b] < min_grp && rare_left)) {
                cat_bitset_set(cand.left_bitset, static_cast<std::uint8_t>(b));
            }
        }
        cand.valid = true;
    }
    return cand;
}

std::size_t collect_small_pair_rows(const std::uint8_t* leaf_ids, const std::uint32_t* rows,
                                    std::size_t n_root, bool is_contiguous, const float* g_seq,
                                    const float* h_seq, const std::int32_t* leaf_c,
                                    std::size_t n_leaves, int n_threads, SymmetricWorkspace& sym,
                                    std::uint8_t* small_bit_out) noexcept {
    const std::size_t n_pairs = n_leaves / 2U;
    for (std::size_t p = 0U; p < n_pairs; ++p) {
        small_bit_out[p] = (leaf_c[2U * p] <= leaf_c[2U * p + 1U]) ? 0U : 1U;
    }
    const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
    const bool use_omp = (n_threads > 1) && (n_chunks > 1U) && (n_root >= 32768U);
    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            std::size_t cnt = 0U;
            for (std::size_t t = r0; t < r1; ++t) {
                const std::uint8_t l = leaf_ids[t];
                if ((l & 1U) == small_bit_out[l >> 1U]) {
                    ++cnt;
                }
            }
            sym.chunk_small_counts[cu] = cnt;
        }
    } else {
        for (std::size_t c = 0U; c < n_chunks; ++c) {
            const std::size_t r0 = c * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            std::size_t cnt = 0U;
            for (std::size_t t = r0; t < r1; ++t) {
                const std::uint8_t l = leaf_ids[t];
                if ((l & 1U) == small_bit_out[l >> 1U]) {
                    ++cnt;
                }
            }
            sym.chunk_small_counts[c] = cnt;
        }
    }

    std::size_t n_small = 0U;
    sym.chunk_small_offs[0] = 0U;
    for (std::size_t c = 0U; c < n_chunks; ++c) {
        n_small += sym.chunk_small_counts[c];
        sym.chunk_small_offs[c + 1U] = n_small;
    }
    if (n_small == 0U) {
        return 0U;
    }

    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            compact_small_chunk(leaf_ids, rows, is_contiguous, g_seq, h_seq, small_bit_out, r0, r1,
                                sym.chunk_small_offs[cu], sym.chunk_small_offs[cu + 1U], sym);
        }
    } else {
        for (std::size_t c = 0U; c < n_chunks; ++c) {
            const std::size_t r0 = c * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            compact_small_chunk(leaf_ids, rows, is_contiguous, g_seq, h_seq, small_bit_out, r0, r1,
                                sym.chunk_small_offs[c], sym.chunk_small_offs[c + 1U], sym);
        }
    }
    return n_small;
}

namespace {

// The QBin twin of a HistBin buffer of the workspace (same offset in the mirrored QBin buffer).
QBin* qtwin(SymmetricWorkspace& sym, const HistBin* h) noexcept {
    const auto in = [h](const auto& buf) {
        return buf.size() > 0U && h >= buf.data() && h < buf.data() + buf.size();
    };
    if (in(sym.axis_multi_hists)) {
        return sym.q_axis.data() + (h - sym.axis_multi_hists.data());
    }
    if (in(sym.efb_hists)) {
        return sym.q_efb.data() + (h - sym.efb_hists.data());
    }
    return nullptr;
}

// build_sym_feature_hist on quantized gradients (MITER_EXP_QHIST): one packed add per row. Integer
// sums do not depend on the order, so the chunk waves are only kept for several threads (each wave
// slot a partial histogram, summed after).
void qbuild_sym_feature_hist(const std::uint8_t* col, const std::uint32_t* rows,
                             std::size_t n_root, bool is_contiguous, const std::uint8_t* leaf_ids,
                             std::size_t d, std::size_t depth_limit, std::size_t n_leaves,
                             std::size_t stride, bool allow_wave, int n_threads,
                             std::size_t n_small, const std::uint8_t* small_bit,
                             SymmetricWorkspace& sym, HistBin* hist_f, HistBin* prev_f,
                             const std::int32_t* leaf_c) noexcept {
    const bool use_sub = sym.use_axis_sub && (d >= 1U);
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
    const std::size_t n_pairs = n_leaves / 2U;
    QBin* qh = qtwin(sym, hist_f);
    QBin* qp = (prev_f != nullptr) ? sym.q_prev.data() + (prev_f - sym.prev_axis_hists.data())
                                   : nullptr;
    // Leaves (or pairs, with subtraction) whose histogram is built here.
    const std::size_t n_slots = use_sub ? n_pairs : n_leaves;
    const auto slot_live = [&](std::size_t l) {
        if (!empty_leaves) {
            return true;
        }
        return use_sub ? (leaf_c[2U * l + small_bit[l]] > 0) : (leaf_c[l] > 0);
    };
    const auto zero = [&](QBin* dst) {
        for (std::size_t l = 0; l < n_slots; ++l) {
            if (slot_live(l)) {
                std::memset(static_cast<void*>(dst + l * stride), 0, stride * sizeof(QBin));
            }
        }
    };
    zero(qh);
    const std::uint32_t* r_all = use_sub ? sym.small_rows.data() : rows;
    const std::uint8_t* ids = use_sub ? sym.small_pairs.data() : leaf_ids;
    const std::size_t cnt = use_sub ? n_small : n_root;
    const std::uint64_t* qw = use_sub ? sym.small_qw.data() : sym.q_w.data();
    const bool contig = use_sub ? false : is_contiguous;
    const std::size_t n_chunks = (cnt + kDetChunkRows - 1U) / kDetChunkRows;
    const bool use_wave = allow_wave && n_threads > 1 && (n_chunks > 1U) && (cnt >= 32768U);
    const std::size_t strides[1] = {stride};
    if (!use_wave) {
        const std::uint8_t* cols[1] = {col};
        QBin* hs[1] = {qh};
        qbuild_group_dispatch(1U, use_sub, cols, r_all, cnt, contig, ids, strides, qw, hs);
    } else {
        // Row ranges in parallel into the wave slots, then summed into qh (exact integer adds).
        const std::size_t elems = n_slots * stride;
        for (std::size_t w_base = 0; w_base < n_chunks; w_base += kWaveChunks) {
            const std::size_t w_len = std::min(kWaveChunks, n_chunks - w_base);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
            for (std::ptrdiff_t w = 0; w < static_cast<std::ptrdiff_t>(w_len); ++w) {
                const auto wu = static_cast<std::size_t>(w);
                const std::size_t c = w_base + wu;
                const std::size_t r0 = c * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, cnt);
                QBin* wh = sym.q_wave.data() + wu * elems;
                zero(wh);
                const std::uint8_t* cols[1] = {contig ? col + r0 : col};
                QBin* hs[1] = {wh};
                qbuild_group_dispatch(1U, use_sub, cols, contig ? nullptr : r_all + r0, r1 - r0,
                                      contig, ids + r0, strides, qw + r0, hs);
            }
            for (std::size_t w = 0; w < w_len; ++w) {
                const QBin* wh = sym.q_wave.data() + w * elems;
                for (std::size_t l = 0; l < n_slots; ++l) {
                    if (!slot_live(l)) {
                        continue;
                    }
                    const std::size_t off = l * stride;
                    for (std::size_t b = 0; b < stride; ++b) {
                        qh[off + b] += wh[off + b];
                    }
                }
            }
        }
    }
    if (use_sub) {
        qreconstruct_from_small(qh, qp, small_bit, n_pairs, stride, leaf_c);
    }
    if (sym.use_axis_sub && (d + 1U < depth_limit) && qp != nullptr) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (!empty_leaves || leaf_c[l] > 0) {
                std::memcpy(static_cast<void*>(qp + l * stride),
                            static_cast<const void*>(qh + l * stride), stride * sizeof(QBin));
            }
        }
    }
    qbins_to_hist(qh, hist_f, n_leaves, stride, leaf_c, sym);
}

} // namespace

void build_sym_feature_hist(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
                            bool is_contiguous, const std::uint8_t* leaf_ids, const float* g_seq,
                            const float* h_seq, std::size_t d, std::size_t depth_limit,
                            std::size_t n_leaves, std::size_t stride, bool allow_wave,
                            int n_threads, std::size_t n_small, const std::uint8_t* small_bit,
                            SymmetricWorkspace& sym, HistBin* hist_f, HistBin* prev_f,
                            const std::int32_t* leaf_c) noexcept {
    const bool use_sub = sym.use_axis_sub && (d >= 1U);
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
    if (sym.q_int) {
        qbuild_sym_feature_hist(col, rows, n_root, is_contiguous, leaf_ids, d, depth_limit,
                                n_leaves, stride, allow_wave, n_threads, n_small, small_bit, sym,
                                hist_f, prev_f, leaf_c);
        return;
    }
    if (!use_sub) {
        const std::size_t h_elems = n_leaves * stride;
        zero_active_leaves(hist_f, n_leaves, stride, leaf_c);
        const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
        const bool use_wave = allow_wave && (n_chunks > 1U) && (n_root >= 32768U);
        if (!use_wave) {
            build_axis_hist_feat(col, rows, 0U, n_root, is_contiguous, leaf_ids, stride, g_seq,
                                 h_seq, hist_f);
        } else {
            for (std::size_t w_base = 0; w_base < n_chunks; w_base += kWaveChunks) {
                const std::size_t w_len = std::min(kWaveChunks, n_chunks - w_base);
                if (n_threads > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                    for (std::ptrdiff_t w = 0; w < static_cast<std::ptrdiff_t>(w_len); ++w) {
                        const auto wu = static_cast<std::size_t>(w);
                        const std::size_t c = w_base + wu;
                        const std::size_t r0 = c * kDetChunkRows;
                        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                        HistBin* wh = sym.wave_hists.data() + wu * h_elems;
                        zero_active_leaves(wh, n_leaves, stride, leaf_c);
                        build_axis_hist_feat(col, rows, r0, r1, is_contiguous, leaf_ids, stride,
                                             g_seq, h_seq, wh);
                    }
                } else {
                    for (std::size_t wu = 0; wu < w_len; ++wu) {
                        const std::size_t c = w_base + wu;
                        const std::size_t r0 = c * kDetChunkRows;
                        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                        HistBin* wh = sym.wave_hists.data() + wu * h_elems;
                        zero_active_leaves(wh, n_leaves, stride, leaf_c);
                        build_axis_hist_feat(col, rows, r0, r1, is_contiguous, leaf_ids, stride,
                                             g_seq, h_seq, wh);
                    }
                }
                for (std::size_t w = 0; w < w_len; ++w) {
                    const HistBin* wh = sym.wave_hists.data() + w * h_elems;
                    if (!empty_leaves) {
                        for (std::size_t b = 0; b < h_elems; ++b) {
                            hist_f[b].g += wh[b].g;
                            hist_f[b].h += wh[b].h;
                            hist_f[b].c += wh[b].c;
                        }
                    } else {
                        for (std::size_t l = 0; l < n_leaves; ++l) {
                            if (leaf_c[l] <= 0) {
                                continue;
                            }
                            const std::size_t off = l * stride;
                            for (std::size_t b = 0; b < stride; ++b) {
                                hist_f[off + b].g += wh[off + b].g;
                                hist_f[off + b].h += wh[off + b].h;
                                hist_f[off + b].c += wh[off + b].c;
                            }
                        }
                    }
                }
            }
        }
    } else {
        const std::size_t n_pairs = n_leaves / 2U;
        const std::size_t small_elems = n_pairs * stride;
        if (!empty_leaves) {
            std::memset(static_cast<void*>(hist_f), 0, small_elems * sizeof(HistBin));
        } else {
            for (std::size_t p = 0; p < n_pairs; ++p) {
                if (leaf_c[2U * p + small_bit[p]] > 0) {
                    std::memset(static_cast<void*>(hist_f + p * stride), 0,
                                stride * sizeof(HistBin));
                }
            }
        }
        const std::uint32_t* s_rows = sym.small_rows.data();
        const std::uint8_t* s_pairs = sym.small_pairs.data();
        const float* sg = sym.small_g.data();
        const float* sh = sym.small_h.data();
        const std::size_t n_small_chunks = (n_small + kDetChunkRows - 1U) / kDetChunkRows;
        const bool use_wave = allow_wave && (n_small_chunks > 1U) && (n_small >= 32768U);
        if (!use_wave) {
            build_axis_hist_small_pairs(col, s_rows, s_pairs, sg, sh, 0U, n_small, stride, hist_f);
        } else {
            for (std::size_t w_base = 0; w_base < n_small_chunks; w_base += kWaveChunks) {
                const std::size_t w_len = std::min(kWaveChunks, n_small_chunks - w_base);
                if (n_threads > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                    for (std::ptrdiff_t w = 0; w < static_cast<std::ptrdiff_t>(w_len); ++w) {
                        const auto wu = static_cast<std::size_t>(w);
                        const std::size_t c = w_base + wu;
                        const std::size_t s0 = c * kDetChunkRows;
                        const std::size_t s1 = std::min(s0 + kDetChunkRows, n_small);
                        HistBin* wh = sym.wave_hists.data() + wu * small_elems;
                        if (!empty_leaves) {
                            std::memset(static_cast<void*>(wh), 0, small_elems * sizeof(HistBin));
                        } else {
                            for (std::size_t p = 0; p < n_pairs; ++p) {
                                if (leaf_c[2U * p + small_bit[p]] > 0) {
                                    std::memset(static_cast<void*>(wh + p * stride), 0,
                                                stride * sizeof(HistBin));
                                }
                            }
                        }
                        build_axis_hist_small_pairs(col, s_rows, s_pairs, sg, sh, s0, s1, stride,
                                                    wh);
                    }
                } else {
                    for (std::size_t wu = 0; wu < w_len; ++wu) {
                        const std::size_t c = w_base + wu;
                        const std::size_t s0 = c * kDetChunkRows;
                        const std::size_t s1 = std::min(s0 + kDetChunkRows, n_small);
                        HistBin* wh = sym.wave_hists.data() + wu * small_elems;
                        if (!empty_leaves) {
                            std::memset(static_cast<void*>(wh), 0, small_elems * sizeof(HistBin));
                        } else {
                            for (std::size_t p = 0; p < n_pairs; ++p) {
                                if (leaf_c[2U * p + small_bit[p]] > 0) {
                                    std::memset(static_cast<void*>(wh + p * stride), 0,
                                                stride * sizeof(HistBin));
                                }
                            }
                        }
                        build_axis_hist_small_pairs(col, s_rows, s_pairs, sg, sh, s0, s1, stride,
                                                    wh);
                    }
                }
                for (std::size_t w = 0; w < w_len; ++w) {
                    const HistBin* wh = sym.wave_hists.data() + w * small_elems;
                    if (!empty_leaves) {
                        for (std::size_t b = 0; b < small_elems; ++b) {
                            hist_f[b].g += wh[b].g;
                            hist_f[b].h += wh[b].h;
                            hist_f[b].c += wh[b].c;
                        }
                    } else {
                        for (std::size_t p = 0; p < n_pairs; ++p) {
                            if (leaf_c[2U * p + small_bit[p]] <= 0) {
                                continue;
                            }
                            const std::size_t off = p * stride;
                            for (std::size_t b = 0; b < stride; ++b) {
                                hist_f[off + b].g += wh[off + b].g;
                                hist_f[off + b].h += wh[off + b].h;
                                hist_f[off + b].c += wh[off + b].c;
                            }
                        }
                    }
                }
            }
        }
        reconstruct_sym_hist_from_small(hist_f, prev_f, small_bit, n_pairs, stride, leaf_c);
    }

    if (sym.use_axis_sub && (d + 1U < depth_limit)) {
        if (!empty_leaves) {
            std::memcpy(static_cast<void*>(prev_f), static_cast<const void*>(hist_f),
                        n_leaves * stride * sizeof(HistBin));
        } else {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (leaf_c[l] > 0) {
                    std::memcpy(static_cast<void*>(prev_f + l * stride),
                                static_cast<const void*>(hist_f + l * stride),
                                stride * sizeof(HistBin));
                }
            }
        }
    }
}

void build_sym_feature_hist_group(
    std::size_t n_feat, const std::uint8_t* const* cols, const std::size_t* strides,
    HistBin* const* hist_fs, HistBin* const* prev_fs, const std::uint32_t* rows, std::size_t n_root,
    bool is_contiguous, const std::uint8_t* leaf_ids, const float* g_seq, const float* h_seq,
    std::size_t d, std::size_t depth_limit, std::size_t n_leaves, std::size_t n_small,
    const std::uint8_t* small_bit, SymmetricWorkspace& sym, const std::int32_t* leaf_c) noexcept {
    const bool use_sub = sym.use_axis_sub && (d >= 1U);
    const std::size_t n_pairs = n_leaves / 2U;
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
    if (sym.q_int) {
        // Integer kernels on quantized gradients (MITER_EXP_QHIST): the QBin twins of hist_fs /
        // prev_fs sit at the same offsets in q_axis / q_prev.
        QBin* qh[4] = {};
        QBin* qp[4] = {};
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            qh[gi] = sym.q_axis.data() + (hist_fs[gi] - sym.axis_multi_hists.data());
            qp[gi] = (prev_fs[gi] != nullptr)
                         ? sym.q_prev.data() + (prev_fs[gi] - sym.prev_axis_hists.data())
                         : nullptr;
            const std::size_t st = strides[gi];
            if (!use_sub) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c == nullptr || leaf_c[l] > 0) {
                        std::memset(static_cast<void*>(qh[gi] + l * st), 0, st * sizeof(QBin));
                    }
                }
            } else {
                for (std::size_t p = 0; p < n_pairs; ++p) {
                    if (!empty_leaves || leaf_c[2U * p + small_bit[p]] > 0) {
                        std::memset(static_cast<void*>(qh[gi] + p * st), 0, st * sizeof(QBin));
                    }
                }
            }
        }
        const bool small = use_sub;
        const std::uint32_t* r = small ? sym.small_rows.data() : rows;
        const std::uint8_t* ids = small ? sym.small_pairs.data() : leaf_ids;
        const std::size_t cnt = small ? n_small : n_root;
        const std::uint64_t* qw = small ? sym.small_qw.data() : sym.q_w.data();
        qbuild_group_dispatch(n_feat, small, cols, r, cnt, is_contiguous, ids, strides, qw, qh);
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            const std::size_t st = strides[gi];
            if (use_sub) {
                qreconstruct_from_small(qh[gi], qp[gi], small_bit, n_pairs, st, leaf_c);
            }
            if (sym.use_axis_sub && (d + 1U < depth_limit) && qp[gi] != nullptr) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (!empty_leaves || leaf_c[l] > 0) {
                        std::memcpy(static_cast<void*>(qp[gi] + l * st),
                                    static_cast<const void*>(qh[gi] + l * st), st * sizeof(QBin));
                    }
                }
            }
            qbins_to_hist(qh[gi], hist_fs[gi], n_leaves, st, leaf_c, sym);
        }
        return;
    }
    if (!use_sub || !empty_leaves) {
        const std::size_t l_cnt = use_sub ? n_pairs : n_leaves;
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            zero_active_leaves(hist_fs[gi], l_cnt, strides[gi], use_sub ? nullptr : leaf_c);
        }
    } else {
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            const std::size_t st = strides[gi];
            for (std::size_t p = 0; p < n_pairs; ++p) {
                if (leaf_c[2U * p + small_bit[p]] > 0) {
                    std::memset(static_cast<void*>(hist_fs[gi] + p * st), 0, st * sizeof(HistBin));
                }
            }
        }
    }
    if (!use_sub) {
        if (sym.unit_h) {
            switch (n_feat) {
            case 4U:
                build_axis_hist_multi<4U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            case 3U:
                build_axis_hist_multi<3U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            case 2U:
                build_axis_hist_multi<2U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            default:
                build_axis_hist_multi<1U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            }
        } else {
            switch (n_feat) {
            case 4U:
                build_axis_hist_multi<4U, false>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                 strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            case 3U:
                build_axis_hist_multi<3U, false>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                 strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            case 2U:
                build_axis_hist_multi<2U, false>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                 strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            default:
                build_axis_hist_multi<1U, false>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                 strides, g_seq, h_seq, n_leaves, hist_fs);
                break;
            }
        }
    } else {
        const std::uint32_t* s_rows = sym.small_rows.data();
        const std::uint8_t* s_pairs = sym.small_pairs.data();
        const float* sg = sym.small_g.data();
        const float* sh = sym.small_h.data();
        if (sym.unit_h) {
            switch (n_feat) {
            case 4U:
                build_axis_hist_small_pairs_multi<4U, true>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                            n_pairs, strides, hist_fs);
                break;
            case 3U:
                build_axis_hist_small_pairs_multi<3U, true>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                            n_pairs, strides, hist_fs);
                break;
            case 2U:
                build_axis_hist_small_pairs_multi<2U, true>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                            n_pairs, strides, hist_fs);
                break;
            default:
                build_axis_hist_small_pairs_multi<1U, true>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                            n_pairs, strides, hist_fs);
                break;
            }
        } else {
            switch (n_feat) {
            case 4U:
                build_axis_hist_small_pairs_multi<4U, false>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                             n_pairs, strides, hist_fs);
                break;
            case 3U:
                build_axis_hist_small_pairs_multi<3U, false>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                             n_pairs, strides, hist_fs);
                break;
            case 2U:
                build_axis_hist_small_pairs_multi<2U, false>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                             n_pairs, strides, hist_fs);
                break;
            default:
                build_axis_hist_small_pairs_multi<1U, false>(cols, s_rows, s_pairs, sg, sh, n_small,
                                                             n_pairs, strides, hist_fs);
                break;
            }
        }
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            reconstruct_sym_hist_from_small(hist_fs[gi], prev_fs[gi], small_bit, n_pairs,
                                            strides[gi], leaf_c);
        }
    }
    if (sym.use_axis_sub && (d + 1U < depth_limit)) {
        if (!empty_leaves) {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                std::memcpy(static_cast<void*>(prev_fs[gi]), static_cast<const void*>(hist_fs[gi]),
                            n_leaves * strides[gi] * sizeof(HistBin));
            }
        } else {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                const std::size_t st = strides[gi];
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        std::memcpy(static_cast<void*>(prev_fs[gi] + l * st),
                                    static_cast<const void*>(hist_fs[gi] + l * st),
                                    st * sizeof(HistBin));
                    }
                }
            }
        }
    }
}

} // namespace miter::sym_detail
