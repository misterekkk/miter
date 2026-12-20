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
#elif defined(__AVX2__) && !defined(MITER_NO_AVX2)
#include <immintrin.h>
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
                          std::size_t r1, bool is_contiguous, const LeafId* leaf_ids,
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
                                 const LeafId* small_pairs, const float* small_g,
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
                           std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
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

// Fused regression Q builder: dst.g += g, dst.h += g*g, dst.c += 1 (true hessian is double(c)).
template <std::size_t G>
void build_axis_hist_multi_regq(const std::uint8_t* const* cols, const std::uint32_t* leaf_rows,
                                std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                                const std::size_t* strides, const float* g_seq,
                                HistBin* const* hists) noexcept {
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : leaf_rows[t];
        const std::size_t l = leaf_ids[t];
        const double gv = static_cast<double>(g_seq[t]);
        const double qv = gv * gv;
        for (std::size_t gi = 0; gi < G; ++gi) {
            HistBin& dst = hists[gi][l * strides[gi] + cols[gi][r]];
            dst.g += gv;
            dst.h += qv;
            dst.c += 1;
        }
    }
}

// Compact 12-byte HistBinF32 builders (MITER_EXP_FAST=f32hist): 2x smaller than 24B HistBin,
// fitting deeper trees' random-scatter working sets inside M4's 128 KB L1d.
using HistBinF32 = SymmetricWorkspace::HistBinF32;

template <std::size_t G, bool UnitH>
void build_axis_hist_multi_f32(const std::uint8_t* const* cols, const std::uint32_t* leaf_rows,
                               std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                               const std::size_t* strides, const float* g_seq, const float* h_seq,
                               HistBinF32* const* hists) noexcept {
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : leaf_rows[t];
        const std::size_t l = leaf_ids[t];
        const float gv = g_seq[t];
        if constexpr (UnitH) {
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBinF32& dst = hists[gi][l * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.c += 1;
            }
        } else {
            const float hv = h_seq[t];
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBinF32& dst = hists[gi][l * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.h += hv;
                dst.c += 1;
            }
        }
    }
}

template <std::size_t G>
void build_axis_hist_multi_regq_f32(const std::uint8_t* const* cols, const std::uint32_t* leaf_rows,
                                    std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                                    const std::size_t* strides, const float* g_seq,
                                    HistBinF32* const* hists) noexcept {
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : leaf_rows[t];
        const std::size_t l = leaf_ids[t];
        const float gv = g_seq[t];
        const float qv = gv * gv;
        for (std::size_t gi = 0; gi < G; ++gi) {
            HistBinF32& dst = hists[gi][l * strides[gi] + cols[gi][r]];
            dst.g += gv;
            dst.h += qv;
            dst.c += 1;
        }
    }
}

template <std::size_t G, bool UnitH>
void build_axis_hist_small_multi_f32(const std::uint8_t* const* cols,
                                     const std::uint32_t* small_rows, const LeafId* small_pairs,
                                     const float* small_g, const float* small_h,
                                     std::size_t n_small, const std::size_t* strides,
                                     HistBinF32* const* hists) noexcept {
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = small_rows[s];
        const std::size_t pr = small_pairs[s];
        const float gv = small_g[s];
        if constexpr (UnitH) {
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBinF32& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.c += 1;
            }
        } else {
            const float hv = small_h[s];
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBinF32& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
                dst.g += gv;
                dst.h += hv;
                dst.c += 1;
            }
        }
    }
}

template <std::size_t G>
void build_axis_hist_small_multi_regq_f32(const std::uint8_t* const* cols,
                                          const std::uint32_t* small_rows,
                                          const LeafId* small_pairs, const float* small_g,
                                          std::size_t n_small, const std::size_t* strides,
                                          HistBinF32* const* hists) noexcept {
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = small_rows[s];
        const std::size_t pr = small_pairs[s];
        const float gv = small_g[s];
        const float qv = gv * gv;
        for (std::size_t gi = 0; gi < G; ++gi) {
            HistBinF32& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
            dst.g += gv;
            dst.h += qv;
            dst.c += 1;
        }
    }
}

void reconstruct_f32_from_small(HistBinF32* hist_f, const HistBinF32* prev_f,
                                const std::uint8_t* small_bit, std::size_t n_pairs,
                                std::size_t stride, const std::int32_t* leaf_c,
                                bool unit_h) noexcept {
    for (std::size_t p = n_pairs; p-- > 0U;) {
        const std::size_t sl = small_bit[p];
        const std::size_t ll = 1U - sl;
        const std::size_t sc = 2U * p + sl;
        const std::size_t lc = 2U * p + ll;
        const bool s_live = (leaf_c == nullptr) || (leaf_c[sc] > 0);
        const bool l_live = (leaf_c == nullptr) || (leaf_c[lc] > 0);
        HistBinF32* small_dst = hist_f + sc * stride;
        HistBinF32* large_dst = hist_f + lc * stride;
        const HistBinF32* src = hist_f + p * stride;
        const HistBinF32* par = prev_f + p * stride;
        if (!s_live && !l_live) {
            continue;
        }
        if (!s_live) {
            std::memcpy(static_cast<void*>(large_dst), static_cast<const void*>(par),
                        stride * sizeof(HistBinF32));
            continue;
        }
        if (!l_live) {
            std::memcpy(static_cast<void*>(small_dst), static_cast<const void*>(src),
                        stride * sizeof(HistBinF32));
            continue;
        }
        for (std::size_t b = 0; b < stride; ++b) {
            const HistBinF32 sb = src[b];
            const HistBinF32 pb = par[b];
            small_dst[b] = sb;
            large_dst[b].g = pb.g - sb.g;
            large_dst[b].h = unit_h ? 0.0F : (pb.h - sb.h);
            large_dst[b].c = pb.c - sb.c;
        }
    }
}

void f32_to_hist(const HistBinF32* src, HistBin* dst, std::size_t n_leaves, std::size_t stride,
                 const std::int32_t* leaf_c, bool unit_h) noexcept {
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c != nullptr && leaf_c[l] <= 0) {
            continue;
        }
        const HistBinF32* sp = src + l * stride;
        HistBin* dp = dst + l * stride;
        if (unit_h) {
            for (std::size_t b = 0; b < stride; ++b) {
                dp[b].g = static_cast<double>(sp[b].g);
                dp[b].h = static_cast<double>(sp[b].c);
                dp[b].c = sp[b].c;
            }
        } else {
            for (std::size_t b = 0; b < stride; ++b) {
                dp[b].g = static_cast<double>(sp[b].g);
                dp[b].h = static_cast<double>(sp[b].h);
                dp[b].c = sp[b].c;
            }
        }
    }
}

template <std::size_t G>
void build_axis_hist_small_pairs_multi_regq(const std::uint8_t* const* cols,
                                            const std::uint32_t* small_rows,
                                            const LeafId* small_pairs, const float* small_g,
                                            std::size_t n_small, const std::size_t* strides,
                                            HistBin* const* hists) noexcept {
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = small_rows[s];
        const std::size_t pr = small_pairs[s];
        const double gv = static_cast<double>(small_g[s]);
        const double qv = gv * gv;
        for (std::size_t gi = 0; gi < G; ++gi) {
            HistBin& dst = hists[gi][pr * strides[gi] + cols[gi][r]];
            dst.g += gv;
            dst.h += qv;
            dst.c += 1;
        }
    }
}

template <std::size_t G, bool UnitH>
void build_axis_hist_small_pairs_multi(const std::uint8_t* const* cols,
                                       const std::uint32_t* small_rows, const LeafId* small_pairs,
                                       const float* small_g, const float* small_h,
                                       std::size_t n_small, std::size_t n_pairs,
                                       const std::size_t* strides, HistBin* const* hists) noexcept {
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
                            std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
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
                                        const std::uint32_t* small_rows, const LeafId* small_pairs,
                                        const std::uint64_t* qw, std::size_t n_small,
                                        const std::size_t* strides, QBin* const* hists) noexcept {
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
                           const LeafId* ids, const std::size_t* strides, const std::uint64_t* qw,
                           QBin* const* hists) noexcept {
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

// reconstruct_sym_hist_from_small on QBin.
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
        // Not __restrict: for pair 0 with the small child on the right, dst_large is hist_f + 0,
        // the same slot as src_small (each element is read before it is written).
        QBin* dst_large = hist_f + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const QBin sh = src_small[b];
            const QBin ph = src_prev[b];
            dst_small[b] = sh;
            dst_large[b] = ph - sh; // every field of the large child is >= 0: no borrow
        }
    }
}

// The small child's rows of [r0, r1) written to [pos, end) of the small-row buffers, in row order.
// Branch-free: every row is written at pos and pos advances only for the kept ones, so the next
// row overwrites a rejected one. The loop stops once [pos, end) is full, so a chunk never writes
// into the next chunk's range.
void compact_small_chunk(const LeafId* leaf_ids, const std::uint32_t* rows, bool is_contiguous,
                         const float* g_seq, const float* h_seq, const std::uint8_t* small_bit,
                         std::size_t r0, std::size_t r1, std::size_t pos, std::size_t end,
                         SymmetricWorkspace& sym) noexcept {
    std::uint32_t* s_rows = sym.small_rows.data();
    LeafId* s_pairs = sym.small_pairs.data();
    float* s_g = sym.small_g.data();
    float* s_h = sym.small_h.data();
    const bool q = sym.q_int;
    std::uint64_t* s_qw = q ? sym.small_qw.data() : nullptr;
    const std::uint64_t* qw = q ? sym.q_w.data() : nullptr;
    for (std::size_t t = r0; t < r1 && pos < end; ++t) {
        const LeafId l = leaf_ids[t];
        s_rows[pos] = is_contiguous ? static_cast<std::uint32_t>(t) : rows[t];
        s_pairs[pos] = static_cast<LeafId>(l >> 1U);
        s_g[pos] = g_seq[t];
        s_h[pos] = h_seq[t];
        if (q) {
            s_qw[pos] = qw[t];
        }
        pos += static_cast<std::size_t>((l & 1U) == small_bit[l >> 1U]);
    }
}

} // namespace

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
        // Not __restrict: for pair 0 with the small child on the right, dst_large is hist_f + 0,
        // the same slot as src_small (each element is read before it is written).
        HistBin* dst_large = hist_f + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const HistBin sh = src_small[b];
            const HistBin ph = src_prev[b];
            dst_small[b] = sh;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
            const float64x2_t vsh = vld1q_f64(&sh.g);
            const float64x2_t vph = vld1q_f64(&ph.g);
            vst1q_f64(&dst_large[b].g, vsubq_f64(vph, vsh));
            dst_large[b].c = ph.c - sh.c;
#elif defined(__AVX2__) && !defined(MITER_NO_AVX2)
            const __m128d vsh = _mm_loadu_pd(&sh.g);
            const __m128d vph = _mm_loadu_pd(&ph.g);
            _mm_storeu_pd(&dst_large[b].g, _mm_sub_pd(vph, vsh));
            dst_large[b].c = ph.c - sh.c;
#else
            dst_large[b] = HistBin{ph.g - sh.g, ph.h - sh.h, ph.c - sh.c};
#endif
        }
    }
}

AxisSplitCandidate scan_sym_axis_feature_f32(
    const Dataset& ds, std::uint32_t f, std::uint16_t nb, bool has_nan, std::size_t n_leaves,
    const SymmetricWorkspace::HistBinF32* fh, const double* leaf_g, const double* leaf_h,
    const std::int32_t* leaf_c, const double* parent_score, double total_h, double lam,
    double min_h, std::int32_t min_c, double min_gain, const Params& params, std::size_t tree_index,
    int level, double gain_floor, const double* leaf_q, const UgNoise* pq, bool regq) noexcept {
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
    acc.run_f32(fh, stride, n_leaves, T, nb, active_nan, leaf_g, leaf_h, leaf_c, parent_score, lam,
                min_h, min_c, leaf_q, pq, regq);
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
                        const auto& cell = fh[l * stride + b];
                        cum_hl += regq ? static_cast<double>(cell.c) : static_cast<double>(cell.h);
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
                        const auto& cell = fh[l * stride + static_cast<std::size_t>(b)];
                        const double hv =
                            regq ? static_cast<double>(cell.c) : static_cast<double>(cell.h);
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

AxisSplitCandidate
scan_sym_axis_feature(const Dataset& ds, std::uint32_t f, std::uint16_t nb, bool has_nan,
                      std::size_t n_leaves, const HistBin* fh, const double* leaf_g,
                      const double* leaf_h, const std::int32_t* leaf_c, const double* parent_score,
                      double total_h, double lam, double min_h, std::int32_t min_c, double min_gain,
                      const Params& params, std::size_t tree_index, int level, double gain_floor,
                      const HistBin* qh, const double* leaf_q, const UgNoise* pq,
                      bool regq) noexcept {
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
            min_h, min_c, qh, leaf_q, pq, regq);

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
                        const HistBin& cell = fh[l * stride + b];
                        cum_hl += regq ? static_cast<double>(cell.c) : cell.h;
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
                        const HistBin& cell = fh[l * stride + static_cast<std::size_t>(b)];
                        const double hv = regq ? static_cast<double>(cell.c) : cell.h;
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

namespace {

/// MITER_EXP_MC=shex: the ordering key of a grouped categorical on stacked class leaves. Softmax
/// gradients sum to 0 over the classes, so the usual key sum_leaves G / H is 0 for every category
/// there. Each group q gets its class vector v_qk = G_qk / (H_qk + cat_smooth) (sums over the real
/// leaves of class k's cells, with EBCAT's shrinkage when on), and the key is v_q's coordinate on
/// the leading principal direction of the H-weighted, centred v (power iteration from the group
/// farthest from the mean, 8 steps: deterministic). K = 2 gives v_q1 = -v_q0 up to the hessian
/// weights, i.e. the per-class order. Ties and the scan below are as without the switch.
template <typename BinG>
void mc_order_scores(CatGroup* groups, int n_groups, const HistBin* fh, std::uint16_t nb,
                     std::size_t n_leaves, std::size_t mc_k, const std::int32_t* leaf_c,
                     const std::int32_t* tot_c, std::int32_t min_grp, double smooth,
                     const BinG& bin_g) {
    const std::size_t n_real = n_leaves / mc_k;
    const auto ng = static_cast<std::size_t>(n_groups);
    std::vector<double> vec(ng * mc_k, 0.0);
    std::vector<double> wq(ng, 0.0);
    std::vector<double> mu(mc_k, 0.0);
    double w_tot = 0.0;
    for (std::size_t q = 0; q < ng; ++q) {
        const std::int16_t bin = groups[q].bin;
        for (std::size_t k = 0; k < mc_k; ++k) {
            double gs = 0.0;
            double hs = 0.0;
            for (std::uint16_t b = 0; b < nb; ++b) {
                const bool in_group = (bin >= 0) ? (b == static_cast<std::uint16_t>(bin))
                                                 : (tot_c[b] > 0 && tot_c[b] < min_grp);
                if (!in_group) {
                    continue;
                }
                for (std::size_t l = k * n_real; l < (k + 1U) * n_real; ++l) {
                    if (leaf_c[l] <= 0) {
                        continue; // an empty leaf's histogram is not rebuilt: stale bins
                    }
                    gs += bin_g(l, b);
                    hs += fh[l * nb + b].h;
                }
            }
            const double den = hs + smooth;
            vec[q * mc_k + k] = (den > 0.0) ? gs / den : 0.0;
            wq[q] += hs;
        }
        w_tot += wq[q];
        for (std::size_t k = 0; k < mc_k; ++k) {
            mu[k] += wq[q] * vec[q * mc_k + k];
        }
    }
    if (!(w_tot > 0.0)) {
        return;
    }
    for (std::size_t k = 0; k < mc_k; ++k) {
        mu[k] /= w_tot;
    }
    for (std::size_t q = 0; q < ng; ++q) {
        for (std::size_t k = 0; k < mc_k; ++k) {
            vec[q * mc_k + k] -= mu[k];
        }
    }
    std::size_t anchor = 0U;
    double max_e = -1.0;
    for (std::size_t q = 0; q < ng; ++q) {
        double e = 0.0;
        for (std::size_t k = 0; k < mc_k; ++k) {
            e += vec[q * mc_k + k] * vec[q * mc_k + k];
        }
        e *= wq[q];
        if (e > max_e) {
            max_e = e;
            anchor = q;
        }
    }
    std::vector<double> u(vec.begin() + static_cast<std::ptrdiff_t>(anchor * mc_k),
                          vec.begin() + static_cast<std::ptrdiff_t>((anchor + 1U) * mc_k));
    std::vector<double> nxt(mc_k);
    for (int it = 0; it <= 8; ++it) {
        double n2 = 0.0;
        for (const double x : u) {
            n2 += x * x;
        }
        if (!(n2 > 0.0)) {
            return; // every group at the mean: keep the default key
        }
        const double inv = 1.0 / std::sqrt(n2);
        for (double& x : u) {
            x *= inv;
        }
        if (it == 8) {
            break;
        }
        std::fill(nxt.begin(), nxt.end(), 0.0);
        for (std::size_t q = 0; q < ng; ++q) {
            double proj = 0.0;
            for (std::size_t k = 0; k < mc_k; ++k) {
                proj += vec[q * mc_k + k] * u[k];
            }
            for (std::size_t k = 0; k < mc_k; ++k) {
                nxt[k] += wq[q] * proj * vec[q * mc_k + k];
            }
        }
        u.swap(nxt);
    }
    for (std::size_t q = 0; q < ng; ++q) {
        double proj = 0.0;
        for (std::size_t k = 0; k < mc_k; ++k) {
            proj += vec[q * mc_k + k] * u[k];
        }
        groups[q].score = proj;
    }
}

} // namespace

CatSplitCandidate scan_sym_cat_feature(std::uint32_t f, std::uint16_t nb, std::size_t n_leaves,
                                       const HistBin* fh, const double* leaf_g,
                                       const double* leaf_h, const std::int32_t* leaf_c,
                                       double total_h, double lam, double min_h, std::int32_t min_c,
                                       double min_gain, const Params& params, const HistBin* qh,
                                       const double* leaf_q, double ebcat_v, const UgNoise* pq,
                                       bool eb_own_prior, std::size_t mc_k) noexcept {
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
        // MITER_EXP_BRD=sparsebin (BRD v2.1 F4a): a binary column's children get the sandwich
        // floor on their noise (eval_multi_leaf_gain_ug).
        // (the sandwich sums are in qh's .h field, snd_build_qhist).
        const bool snd_bin =
            pq != nullptr && pq->snd_bin && n_used == 2 && qh != nullptr && nb <= kSndMaxBins;
        LeafBuf<double> snd_tot(leaf_buf_n(n_leaves));
        LeafBuf<double> snd_l(leaf_buf_n(n_leaves));
        if (snd_bin) {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (leaf_c[l] <= 0) {
                    continue; // never written for an empty leaf (stale); unused there (issue #26)
                }
                for (std::uint16_t b = 0; b < nb; ++b) {
                    snd_tot[l] += qh[l * nb + b].h;
                }
            }
        }
        LeafBuf<double> pscore(leaf_buf_n(n_leaves));
        // qh == nullptr with pq: UGAIN without Q histograms (SymmetricWorkspace::ug_skip_q).
        const bool use_ug = qh != nullptr || pq != nullptr;
        if (use_ug) {
            ugain_parent_scores(leaf_g, leaf_h, leaf_c, leaf_q, n_leaves, lam, pscore, pq);
        } else {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                pscore[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0)
                                ? (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam)
                                : 0.0;
            }
        }
        LeafBuf<double> gl(leaf_buf_n(n_leaves));
        LeafBuf<double> hl(leaf_buf_n(n_leaves));
        LeafBuf<double> ql(leaf_buf_n(n_leaves));
        LeafBuf<std::int32_t> cl(leaf_buf_n(n_leaves));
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
                    ql[l] = (qh != nullptr) ? qh[l * nb + b].g : 0.0;
                    snd_l[l] = snd_bin ? qh[l * nb + b].h : 0.0;
                } else {
                    gl[l] = 0.0;
                    hl[l] = 0.0;
                    cl[l] = 0;
                    ql[l] = 0.0;
                }
            }
            double gain = 0.0;
            const bool ok =
                use_ug
                    ? eval_multi_leaf_gain_ug(gl, hl, cl, ql, leaf_g, leaf_h, leaf_c, leaf_q,
                                              pscore, n_leaves, lam, min_h, min_c, min_gain, gain,
                                              pq, 0.0, 0.0, snd_bin ? snd_l.data() : nullptr,
                                              snd_bin ? snd_tot.data() : nullptr)
                    : eval_multi_leaf_gain(gl, hl, cl, leaf_g, leaf_h, leaf_c, pscore, n_leaves,
                                           lam, min_h, min_c, min_gain, gain);
            if (ok && gain > cand.gain) {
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

    // MITER_EXP_EBCAT: shrink each (leaf, bin) gradient sum toward its leaf mean; the search
    // below runs on the shrunken sums (h and c unchanged), with the leaves' shrunken totals in
    // place of leaf_g. tau2 = 0 means no evidence that the categories differ: no partition split.
    // With MITER_EXP_UGAIN (qh != nullptr) the partition is scored by its posterior expected gain:
    // the Q of a child is minus the posterior variance of its shrunken sum (ebcat_post_var), not
    // the rows' sum of g^2 (that noise is already taken out by the shrinkage). With
    // MITER_EXP_UGAIN=pq the noise variance is each leaf's posterior phi_l (pq->phi), the one
    // estimate the level's other statistics use; otherwise the tree's v.
    const bool eb = ebcat_v >= 0.0;
    const bool eb_post = eb && qh != nullptr;
    // MITER_EXP_SMALLH: every bin's precision is its secant information (exp_noise::sec_h).
    const double sh_r = (pq != nullptr) ? pq->sh_r : 0.0;
    const double sh_hc = (pq != nullptr) ? pq->sh_hcap : 0.0;
    double eb_tau2 = 0.0;
    LeafBuf<double> eb_m(leaf_buf_n(n_leaves));
    LeafBuf<double> eb_leaf_g(leaf_buf_n(n_leaves));
    LeafBuf<double> eb_v(leaf_buf_n(n_leaves));
    LeafBuf<double> eb_negv(leaf_buf_n(n_leaves)); // minus the leaf's posterior variance (its "Q")
    if (eb) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            eb_v[l] = (pq != nullptr) ? pq->phi[l] : ebcat_v;
            // With the Q channel: the noise within this feature's categories (LEAF #3).
            if (qh != nullptr && leaf_c[l] > 0) {
                const double vw = ebcat_within_v(fh + l * nb, qh + l * nb, nb, sh_r, sh_hc);
                if (vw > 0.0) {
                    eb_v[l] = vw;
                }
            }
        }
        eb_tau2 = ebcat_tau2(fh, n_leaves, nb, nb, leaf_c, ebcat_v, eb_m,
                             (pq != nullptr || qh != nullptr) ? eb_v.data() : nullptr, sh_r, sh_hc,
                             pq != nullptr && pq->sc_q);
        if (!(eb_tau2 > 0.0)) {
            return cand;
        }
        std::fill(tot_g, tot_g + nb, 0.0);
        for (std::size_t l = 0; l < n_leaves; ++l) {
            eb_leaf_g[l] = 0.0;
            eb_negv[l] = 0.0;
            if (leaf_c[l] <= 0) {
                continue;
            }
            for (std::uint16_t b = 0; b < nb; ++b) {
                const HistBin& hb = fh[l * nb + b];
                if (hb.c > 0) {
                    const double hs =
                        exp_noise::sec_h(hb.g, hb.h, sh_r, static_cast<double>(hb.c) * sh_hc);
                    const double gt = ebcat_shrunk_g(hb.g, hs, eb_m[l], eb_tau2, eb_v[l]);
                    tot_g[b] += gt;
                    eb_leaf_g[l] += gt;
                    eb_negv[l] -= ebcat_post_var(hs, eb_tau2, eb_v[l]);
                }
            }
        }
    }
    const double* lg_use = eb ? eb_leaf_g.data() : leaf_g;
    const double* lq_use = eb_post ? eb_negv.data() : leaf_q;
    const UgNoise* pq_use = eb_post ? nullptr : pq;
    const auto bin_g = [&](std::size_t l, std::size_t b) {
        const HistBin& hb = fh[l * nb + b];
        return eb ? ((hb.c > 0)
                         ? ebcat_shrunk_g(hb.g,
                                          exp_noise::sec_h(hb.g, hb.h, sh_r,
                                                           static_cast<double>(hb.c) * sh_hc),
                                          eb_m[l], eb_tau2, eb_v[l])
                         : 0.0)
                  : hb.g;
    };
    const auto bin_q = [&](std::size_t l, std::size_t b) {
        if (eb_post) {
            const HistBin& hb = fh[l * nb + b];
            return (hb.c > 0) ? -ebcat_post_var(exp_noise::sec_h(hb.g, hb.h, sh_r,
                                                                 static_cast<double>(hb.c) * sh_hc),
                                                eb_tau2, eb_v[l])
                              : 0.0;
        }
        return qh[l * nb + b].g;
    };

    CatGroup groups[256];
    int n_groups = 0;
    std::int32_t rare_c = 0;
    double rare_g = 0.0;
    double rare_h = 0.0;
    // MITER_EXP_MC=shex: tot_c counts each row once per class copy (mc_k times).
    const std::int32_t min_grp =
        std::max(params.min_data_per_group, 1) * static_cast<std::int32_t>(mc_k);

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

    // MITER_EXP_EBCAT=smooth: the estimated prior (tau2) replaces the fixed ones of a shrunken
    // partition, cat_smooth in the ordering (G~ / H is already the posterior mean) and cat_l2 in
    // the gain (the posterior gain already holds the noise).
    const bool own_prior = eb && eb_own_prior;
    const double smooth = own_prior ? 0.0 : params.cat_smooth;
    for (int q = 0; q < n_groups; ++q) {
        const double denom = exp_noise::sec_h(groups[q].g, groups[q].h, sh_r,
                                              static_cast<double>(groups[q].c) * sh_hc) +
                             smooth;
        groups[q].score = (denom > 0.0) ? (groups[q].g / denom) : 0.0;
    }
    if (mc_k > 1U) {
        mc_order_scores(groups, n_groups, fh, nb, n_leaves, mc_k, leaf_c, tot_c, min_grp, smooth,
                        bin_g);
    }
    std::sort(groups, groups + n_groups, [](const CatGroup& a, const CatGroup& b) {
        if (a.score != b.score) {
            return a.score < b.score;
        }
        return a.bin < b.bin;
    });

    const double lam2 = lam + (own_prior ? 0.0 : params.cat_l2);
    LeafBuf<double> pscore2(leaf_buf_n(n_leaves));
    if (qh != nullptr) {
        ugain_parent_scores(lg_use, leaf_h, leaf_c, lq_use, n_leaves, lam2, pscore2, pq_use, sh_r,
                            sh_hc);
    } else {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            pscore2[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam2) > 0.0)
                             ? (lg_use[l] * lg_use[l]) / (leaf_h[l] + lam2)
                             : 0.0;
        }
    }

    const int lim = std::min(std::max(params.max_cat_threshold, 1), n_groups - 1);
    int best_dir = -1;
    int best_t = 0;
    double best_hl = 0.0;

    for (int dir = 0; dir < 2; ++dir) {
        LeafBuf<double> gl(leaf_buf_n(n_leaves));
        LeafBuf<double> hl(leaf_buf_n(n_leaves));
        LeafBuf<double> ql(leaf_buf_n(n_leaves));
        LeafBuf<std::int32_t> cl(leaf_buf_n(n_leaves));
        double cum_hl = 0.0;
        for (int t = 1; t <= lim; ++t) {
            const int q = (dir == 0) ? (t - 1) : (n_groups - t);
            const std::int16_t bin = groups[q].bin;
            if (bin >= 0) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        const HistBin& hb = fh[l * nb + static_cast<std::size_t>(bin)];
                        gl[l] += bin_g(l, static_cast<std::size_t>(bin));
                        hl[l] += hb.h;
                        cl[l] += hb.c;
                        if (qh != nullptr) {
                            ql[l] += bin_q(l, static_cast<std::size_t>(bin));
                        }
                    }
                }
                cum_hl += groups[q].h;
            } else {
                for (std::uint16_t b = 0; b < nb; ++b) {
                    if (tot_c[b] > 0 && tot_c[b] < min_grp) {
                        for (std::size_t l = 0; l < n_leaves; ++l) {
                            if (leaf_c[l] > 0) {
                                const HistBin& hb = fh[l * nb + b];
                                gl[l] += bin_g(l, b);
                                hl[l] += hb.h;
                                cl[l] += hb.c;
                                if (qh != nullptr) {
                                    ql[l] += bin_q(l, b);
                                }
                            }
                        }
                    }
                }
                cum_hl += rare_h;
            }
            double gain = 0.0;
            const bool ok =
                (qh != nullptr)
                    ? eval_multi_leaf_gain_ug(gl, hl, cl, ql, lg_use, leaf_h, leaf_c, lq_use,
                                              pscore2, n_leaves, lam2, min_h, min_c, min_gain, gain,
                                              pq_use, sh_r, sh_hc)
                    : eval_multi_leaf_gain(gl, hl, cl, lg_use, leaf_h, leaf_c, pscore2, n_leaves,
                                           lam2, min_h, min_c, min_gain, gain);
            if (ok && gain > cand.gain) {
                cand.gain = gain;
                best_dir = dir;
                best_t = t;
                best_hl = cum_hl;
            }
        }
    }

    if (eb && best_dir >= 0) {
        // MITER_EXP_EBCAT: a gain within rounding of 0 is no gain.
        double ps = 0.0;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            ps += std::fabs(pscore2[l]);
        }
        if (!(cand.gain > 1e-12 * ps)) {
            return CatSplitCandidate{};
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

std::size_t collect_small_pair_rows(const LeafId* leaf_ids, const std::uint32_t* rows,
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
                const LeafId l = leaf_ids[t];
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
                const LeafId l = leaf_ids[t];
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

void build_sym_feature_hist(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
                            bool is_contiguous, const LeafId* leaf_ids, const float* g_seq,
                            const float* h_seq, std::size_t d, std::size_t depth_limit,
                            std::size_t n_leaves, std::size_t stride, bool allow_wave,
                            int n_threads, std::size_t n_small, const std::uint8_t* small_bit,
                            SymmetricWorkspace& sym, HistBin* hist_f, HistBin* prev_f,
                            const std::int32_t* leaf_c) noexcept {
    const bool use_sub = sym.use_axis_sub && (d >= 1U);
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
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
        const LeafId* s_pairs = sym.small_pairs.data();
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

void build_sym_feature_hist_group(std::size_t n_feat, const std::uint8_t* const* cols,
                                  const std::size_t* strides, HistBin* const* hist_fs,
                                  HistBin* const* prev_fs, const std::uint32_t* rows,
                                  std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                                  const float* g_seq, const float* h_seq, std::size_t d,
                                  std::size_t depth_limit, std::size_t n_leaves,
                                  std::size_t n_small, const std::uint8_t* small_bit,
                                  SymmetricWorkspace& sym, const std::int32_t* leaf_c,
                                  bool regq, bool skip_conv) noexcept {
    const bool use_sub = sym.use_axis_sub && (d >= 1U);
    const std::size_t n_pairs = n_leaves / 2U;
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
    if (sym.f32hist_active && !sym.q_int && !sym.axis_hists_f32.empty()) {
        // 12-byte HistBinF32 fast path (MITER_EXP_FAST=f32hist): same offsets as axis_multi_hists.
        HistBinF32* fh[4] = {};
        HistBinF32* fp[4] = {};
        const bool have_prev = sym.use_axis_sub && !sym.prev_hists_f32.empty();
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            fh[gi] = sym.axis_hists_f32.data() + (hist_fs[gi] - sym.axis_multi_hists.data());
            fp[gi] = (have_prev && prev_fs[gi] != nullptr)
                         ? sym.prev_hists_f32.data() + (prev_fs[gi] - sym.prev_axis_hists.data())
                         : nullptr;
            const std::size_t st = strides[gi];
            if (!use_sub) {
                if (!empty_leaves) {
                    std::memset(static_cast<void*>(fh[gi]), 0, n_leaves * st * sizeof(HistBinF32));
                } else {
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        if (leaf_c[l] > 0) {
                            std::memset(static_cast<void*>(fh[gi] + l * st), 0,
                                        st * sizeof(HistBinF32));
                        }
                    }
                }
            } else if (!empty_leaves) {
                std::memset(static_cast<void*>(fh[gi]), 0, n_pairs * st * sizeof(HistBinF32));
            } else {
                for (std::size_t p = 0; p < n_pairs; ++p) {
                    if (leaf_c[2U * p + small_bit[p]] > 0) {
                        std::memset(static_cast<void*>(fh[gi] + p * st), 0,
                                    st * sizeof(HistBinF32));
                    }
                }
            }
        }
        const bool uh = sym.unit_h && !regq;
        if (!use_sub) {
            if (regq) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_regq_f32<4U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_regq_f32<3U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_regq_f32<2U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_regq_f32<1U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                }
            } else if (uh) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_f32<4U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_f32<3U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_f32<2U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_f32<1U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                }
            } else {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_f32<4U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_f32<3U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_f32<2U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_f32<1U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                }
            }
        } else {
            const std::uint32_t* s_rows = sym.small_rows.data();
            const LeafId* s_pairs = sym.small_pairs.data();
            const float* sg = sym.small_g.data();
            const float* sh = sym.small_h.data();
            if (regq) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_regq_f32<4U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_regq_f32<3U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_regq_f32<2U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_regq_f32<1U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                }
            } else if (uh) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_f32<4U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_f32<3U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_f32<2U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_f32<1U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                }
            } else {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_f32<4U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_f32<3U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_f32<2U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_f32<1U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                }
            }
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                reconstruct_f32_from_small(fh[gi], fp[gi], small_bit, n_pairs, strides[gi], leaf_c,
                                           uh);
            }
        }
        if (have_prev && (d + 1U < depth_limit)) {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                if (fp[gi] == nullptr) {
                    continue;
                }
                const std::size_t st = strides[gi];
                if (!empty_leaves) {
                    std::memcpy(static_cast<void*>(fp[gi]), static_cast<const void*>(fh[gi]),
                                n_leaves * st * sizeof(HistBinF32));
                } else {
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        if (leaf_c[l] > 0) {
                            std::memcpy(static_cast<void*>(fp[gi] + l * st),
                                        static_cast<const void*>(fh[gi] + l * st),
                                        st * sizeof(HistBinF32));
                        }
                    }
                }
            }
        }
        if (!skip_conv) {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                f32_to_hist(fh[gi], hist_fs[gi], n_leaves, strides[gi], leaf_c, uh);
            }
        }
        return;
    }
    if (regq) {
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
                        std::memset(static_cast<void*>(hist_fs[gi] + p * st), 0,
                                    st * sizeof(HistBin));
                    }
                }
            }
        }
        if (!use_sub) {
            switch (n_feat) {
            case 4U:
                build_axis_hist_multi_regq<4U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            case 3U:
                build_axis_hist_multi_regq<3U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            case 2U:
                build_axis_hist_multi_regq<2U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            default:
                build_axis_hist_multi_regq<1U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            }
        } else {
            const std::uint32_t* s_rows = sym.small_rows.data();
            const LeafId* s_pairs = sym.small_pairs.data();
            const float* sg = sym.small_g.data();
            switch (n_feat) {
            case 4U:
                build_axis_hist_small_pairs_multi_regq<4U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            case 3U:
                build_axis_hist_small_pairs_multi_regq<3U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            case 2U:
                build_axis_hist_small_pairs_multi_regq<2U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            default:
                build_axis_hist_small_pairs_multi_regq<1U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            }
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                reconstruct_sym_hist_from_small(hist_fs[gi], prev_fs[gi], small_bit, n_pairs,
                                                strides[gi], leaf_c);
            }
        }
        if (sym.use_axis_sub && (d + 1U < depth_limit)) {
            if (!empty_leaves) {
                for (std::size_t gi = 0; gi < n_feat; ++gi) {
                    std::memcpy(static_cast<void*>(prev_fs[gi]),
                                static_cast<const void*>(hist_fs[gi]),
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
        return;
    }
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
        const LeafId* ids = small ? sym.small_pairs.data() : leaf_ids;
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
        const LeafId* s_pairs = sym.small_pairs.data();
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

void build_obl_pool_hist_group(std::size_t n_feat, const std::uint8_t* const* cols,
                               const std::size_t* strides, HistBin* const* hist_fs,
                               HistBin* const* prev_fs, const std::uint32_t* rows,
                               std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                               const float* g_seq, const float* h_seq, std::size_t d,
                               std::size_t depth_limit, std::size_t n_leaves, std::size_t n_small,
                               const std::uint8_t* small_bit, SymmetricWorkspace& sym,
                               const std::int32_t* leaf_c, bool use_sub_cfg, bool regq,
                               bool skip_conv) noexcept {
    const bool use_sub = use_sub_cfg && (d >= 1U);
    const std::size_t n_pairs = n_leaves / 2U;
    const bool empty_leaves = any_empty_leaf(leaf_c, n_leaves);
    if (sym.f32hist_active && !sym.obl_pool_hists_f32.empty() &&
        sym.obl_pool_hists_f32.size() >= sym.obl_pool_hists.size() &&
        (!use_sub || sym.obl_pool_prev_f32.size() >= sym.obl_pool_prev.size())) {
        HistBinF32* fh[4] = {};
        HistBinF32* fp[4] = {};
        const bool have_prev = use_sub_cfg && !sym.obl_pool_prev_f32.empty() &&
                               sym.obl_pool_prev_f32.size() >= sym.obl_pool_prev.size();
        for (std::size_t gi = 0; gi < n_feat; ++gi) {
            fh[gi] = sym.obl_pool_hists_f32.data() + (hist_fs[gi] - sym.obl_pool_hists.data());
            fp[gi] = (have_prev && prev_fs[gi] != nullptr)
                         ? sym.obl_pool_prev_f32.data() + (prev_fs[gi] - sym.obl_pool_prev.data())
                         : nullptr;
            const std::size_t st = strides[gi];
            if (!use_sub) {
                if (!empty_leaves) {
                    std::memset(static_cast<void*>(fh[gi]), 0, n_leaves * st * sizeof(HistBinF32));
                } else {
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        if (leaf_c[l] > 0) {
                            std::memset(static_cast<void*>(fh[gi] + l * st), 0,
                                        st * sizeof(HistBinF32));
                        }
                    }
                }
            } else if (!empty_leaves) {
                std::memset(static_cast<void*>(fh[gi]), 0, n_pairs * st * sizeof(HistBinF32));
            } else {
                for (std::size_t p = 0; p < n_pairs; ++p) {
                    if (leaf_c[2U * p + small_bit[p]] > 0) {
                        std::memset(static_cast<void*>(fh[gi] + p * st), 0,
                                    st * sizeof(HistBinF32));
                    }
                }
            }
        }
        const bool uh = sym.unit_h && !regq;
        if (!use_sub) {
            if (regq) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_regq_f32<4U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_regq_f32<3U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_regq_f32<2U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_regq_f32<1U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                       strides, g_seq, fh);
                    break;
                }
            } else if (uh) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_f32<4U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_f32<3U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_f32<2U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_f32<1U, true>(cols, rows, n_root, is_contiguous, leaf_ids,
                                                        strides, g_seq, h_seq, fh);
                    break;
                }
            } else {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_multi_f32<4U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                case 3U:
                    build_axis_hist_multi_f32<3U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                case 2U:
                    build_axis_hist_multi_f32<2U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                default:
                    build_axis_hist_multi_f32<1U, false>(cols, rows, n_root, is_contiguous,
                                                         leaf_ids, strides, g_seq, h_seq, fh);
                    break;
                }
            }
        } else {
            const std::uint32_t* s_rows = sym.small_rows.data();
            const LeafId* s_pairs = sym.small_pairs.data();
            const float* sg = sym.small_g.data();
            const float* sh = sym.small_h.data();
            if (regq) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_regq_f32<4U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_regq_f32<3U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_regq_f32<2U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_regq_f32<1U>(cols, s_rows, s_pairs, sg, n_small,
                                                             strides, fh);
                    break;
                }
            } else if (uh) {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_f32<4U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_f32<3U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_f32<2U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_f32<1U, true>(cols, s_rows, s_pairs, sg, sh,
                                                              n_small, strides, fh);
                    break;
                }
            } else {
                switch (n_feat) {
                case 4U:
                    build_axis_hist_small_multi_f32<4U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                case 3U:
                    build_axis_hist_small_multi_f32<3U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                case 2U:
                    build_axis_hist_small_multi_f32<2U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                default:
                    build_axis_hist_small_multi_f32<1U, false>(cols, s_rows, s_pairs, sg, sh,
                                                               n_small, strides, fh);
                    break;
                }
            }
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                reconstruct_f32_from_small(fh[gi], fp[gi], small_bit, n_pairs, strides[gi], leaf_c,
                                           uh);
            }
        }
        if (have_prev && (d + 1U < depth_limit)) {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                if (fp[gi] == nullptr) {
                    continue;
                }
                const std::size_t st = strides[gi];
                if (!empty_leaves) {
                    std::memcpy(static_cast<void*>(fp[gi]), static_cast<const void*>(fh[gi]),
                                n_leaves * st * sizeof(HistBinF32));
                } else {
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        if (leaf_c[l] > 0) {
                            std::memcpy(static_cast<void*>(fp[gi] + l * st),
                                        static_cast<const void*>(fh[gi] + l * st),
                                        st * sizeof(HistBinF32));
                        }
                    }
                }
            }
        }
        if (!skip_conv) {
            for (std::size_t gi = 0; gi < n_feat; ++gi) {
                f32_to_hist(fh[gi], hist_fs[gi], n_leaves, strides[gi], leaf_c, uh);
            }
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
        if (regq) {
            switch (n_feat) {
            case 4U:
                build_axis_hist_multi_regq<4U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            case 3U:
                build_axis_hist_multi_regq<3U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            case 2U:
                build_axis_hist_multi_regq<2U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            default:
                build_axis_hist_multi_regq<1U>(cols, rows, n_root, is_contiguous, leaf_ids,
                                               strides, g_seq, hist_fs);
                break;
            }
        } else if (sym.unit_h) {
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
        const LeafId* s_pairs = sym.small_pairs.data();
        const float* sg = sym.small_g.data();
        const float* sh = sym.small_h.data();
        if (regq) {
            switch (n_feat) {
            case 4U:
                build_axis_hist_small_pairs_multi_regq<4U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            case 3U:
                build_axis_hist_small_pairs_multi_regq<3U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            case 2U:
                build_axis_hist_small_pairs_multi_regq<2U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            default:
                build_axis_hist_small_pairs_multi_regq<1U>(cols, s_rows, s_pairs, sg, n_small,
                                                           strides, hist_fs);
                break;
            }
        } else if (sym.unit_h) {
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
    if (use_sub_cfg && (d + 1U < depth_limit)) {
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
