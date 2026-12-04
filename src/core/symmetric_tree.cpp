#include "core/symmetric_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/categorical.hpp"
#include "core/exp_mvs.hpp"
#include "core/rng.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "model/oblivious.hpp"
#include "util/fast_div.hpp"
#include "util/threading.hpp"

namespace miter {

using sym_detail::add_unique_ctr_proj;
using sym_detail::build_efb_bundles;
using sym_detail::build_sym_feature_hist;
using sym_detail::build_sym_feature_hist_group;
using sym_detail::collect_small_pair_rows;
using sym_detail::expand_efb_member;
using sym_detail::find_sym_ctr_split;
using sym_detail::find_sym_oblique_split;
using sym_detail::find_sym_oblique_split_sampled;
using sym_detail::hist_group_size;
using sym_detail::kPurposeExtraTrees;
using sym_detail::kSymMaxLeaves;
using sym_detail::scan_sym_axis_feature;
using sym_detail::scan_sym_cat_feature;
using sym_detail::SymSplitChoice;

namespace {

template <typename Pred>
void advance_sym_leaves(const SymSplitChoice& /*unused*/, std::uint8_t* leaf_ids,
                        std::size_t n_root, std::size_t new_n_leaves, int n_jobs,
                        SymmetricWorkspace& sym, const float* g_seq, const float* h_seq,
                        double* leaf_g, double* leaf_h, std::int32_t* leaf_c, Pred pred) noexcept {
    const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
    const int n_threads = resolve_num_threads(n_jobs);
    if (n_threads > 1 && n_chunks > 1U && n_root >= 32768U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            double* cg = sym.chunk_leaf_g.data() + cu * new_n_leaves;
            double* ch = sym.chunk_leaf_h.data() + cu * new_n_leaves;
            std::int32_t* cc = sym.chunk_leaf_c.data() + cu * new_n_leaves;
            std::memset(static_cast<void*>(cg), 0, new_n_leaves * sizeof(double));
            std::memset(static_cast<void*>(ch), 0, new_n_leaves * sizeof(double));
            std::memset(static_cast<void*>(cc), 0, new_n_leaves * sizeof(std::int32_t));
            for (std::size_t t = r0; t < r1; ++t) {
                const std::uint8_t new_l =
                    static_cast<std::uint8_t>((leaf_ids[t] << 1U) | (pred(t) ? 0U : 1U));
                leaf_ids[t] = new_l;
                cg[new_l] += static_cast<double>(g_seq[t]);
                ch[new_l] += static_cast<double>(h_seq[t]);
                cc[new_l] += 1;
            }
        }
    } else {
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t r0 = c * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            double* cg = sym.chunk_leaf_g.data() + c * new_n_leaves;
            double* ch = sym.chunk_leaf_h.data() + c * new_n_leaves;
            std::int32_t* cc = sym.chunk_leaf_c.data() + c * new_n_leaves;
            std::memset(static_cast<void*>(cg), 0, new_n_leaves * sizeof(double));
            std::memset(static_cast<void*>(ch), 0, new_n_leaves * sizeof(double));
            std::memset(static_cast<void*>(cc), 0, new_n_leaves * sizeof(std::int32_t));
            for (std::size_t t = r0; t < r1; ++t) {
                const std::uint8_t new_l =
                    static_cast<std::uint8_t>((leaf_ids[t] << 1U) | (pred(t) ? 0U : 1U));
                leaf_ids[t] = new_l;
                cg[new_l] += static_cast<double>(g_seq[t]);
                ch[new_l] += static_cast<double>(h_seq[t]);
                cc[new_l] += 1;
            }
        }
    }

    std::memset(static_cast<void*>(leaf_g), 0, new_n_leaves * sizeof(double));
    std::memset(static_cast<void*>(leaf_h), 0, new_n_leaves * sizeof(double));
    std::memset(static_cast<void*>(leaf_c), 0, new_n_leaves * sizeof(std::int32_t));
    for (std::size_t c = 0; c < n_chunks; ++c) {
        const double* cg = sym.chunk_leaf_g.data() + c * new_n_leaves;
        const double* ch = sym.chunk_leaf_h.data() + c * new_n_leaves;
        const std::int32_t* cc = sym.chunk_leaf_c.data() + c * new_n_leaves;
        for (std::size_t l = 0; l < new_n_leaves; ++l) {
            leaf_g[l] += cg[l];
            leaf_h[l] += ch[l];
            leaf_c[l] += cc[l];
        }
    }
}

// MITER_EXP_QHIST: "bits=B[,renew=0|1][,int=0|1][,auto=0|1][,trace=0|1]" or just "B"
// (2 <= B <= 15). Unset / "0" = off.
SymmetricWorkspace::QHistConfig qhist_config_from_env() {
    SymmetricWorkspace::QHistConfig cfg;
    const char* v = std::getenv("MITER_EXP_QHIST"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return cfg;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        const std::size_t eq = tok.find('=');
        const std::string key = (eq == std::string::npos) ? "bits" : tok.substr(0U, eq);
        const std::string val = (eq == std::string::npos) ? tok : tok.substr(eq + 1U);
        if (!tok.empty()) {
            const int iv = static_cast<int>(std::strtol(val.c_str(), nullptr, 10));
            if (key == "bits") {
                cfg.bits = iv;
            } else if (key == "renew") {
                cfg.renew = iv != 0;
            } else if (key == "int") {
                cfg.int_kernels = iv != 0;
            } else if (key == "auto") {
                cfg.auto_bits = iv != 0;
            } else if (key == "trace") {
                cfg.trace = iv != 0;
            } else {
                throw std::invalid_argument("MITER_EXP_QHIST: unknown key " + key);
            }
        }
        pos = end + 1U;
    }
    if (cfg.bits != 0 && (cfg.bits < 2 || cfg.bits > 15)) {
        throw std::invalid_argument("MITER_EXP_QHIST: bits must be in [2, 15]");
    }
    return cfg;
}

// Uniform in [0, 1) from (seed, tree, row): the stochastic rounding of row `row` in tree `tree`.
inline double qhist_uniform(std::uint64_t key, std::uint64_t row) noexcept {
    std::uint64_t z = key ^ (row * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return static_cast<double>(z >> 11U) * 0x1.0p-53;
}

// Smallest power of two s with m / s <= q (m >= 0, q >= 1); 1 when m == 0.
inline double qhist_step(double m, double q) noexcept {
    if (!(m > 0.0)) {
        return 1.0;
    }
    int e = 0;
    const double fr = std::frexp(m / q, &e); // m / q = fr * 2^e, fr in [0.5, 1)
    double s = std::ldexp(1.0, e);
    if (fr == 0.5) {
        s = std::ldexp(1.0, e - 1); // m / q is itself a power of two
    }
    return std::max(s, std::ldexp(1.0, -120));
}

// Smallest b with v < 2^b (v >= 0).
inline unsigned qhist_width(std::uint64_t v) noexcept {
    unsigned b = 0U;
    while (b < 64U && (v >> b) != 0U) {
        ++b;
    }
    return b;
}

// Quantizes this tree's gradients (MITER_EXP_QHIST): integer levels with unbiased stochastic
// rounding keyed by (random_state, tree, row), so the result is independent of the thread count,
// and their dequantized float values (exact: small integer times a power of two).
//
// Packed word: count in [0, cb) bits, hessian levels in [cb, cb + hb), gradient levels (signed) in
// [cb + hb, 64). The widths come from this tree's exact sums (count n_root, sum of hessian levels,
// sum of |gradient levels|): every bin of every histogram sums a subset of the rows, so no field
// ever carries into the next. With unit hessians the hessian field is left out (it equals the
// count). When the fields do not fit in 64 bits the tree uses the double kernels; with auto=1 the
// bits are lowered first (largest B <= bits that fits), down to 2.
void qhist_quantize(SymmetricWorkspace& sym, const float* g_seq, const float* h_seq,
                    const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                    const Params& params, std::size_t tree_index, int n_threads) {
    double gmax = 0.0;
    double hmax = 0.0;
    bool unit = true;
    for (std::size_t t = 0U; t < n_root; ++t) {
        gmax = std::max(gmax, std::fabs(static_cast<double>(g_seq[t])));
        hmax = std::max(hmax, static_cast<double>(h_seq[t]));
        unit = unit && (h_seq[t] == 1.0F);
    }
    if (sym.q_g.size() < n_root) {
        sym.q_g.resize(n_root);
        sym.q_h.resize(n_root);
        sym.q_w.resize(n_root);
    }
    CounterRng key_rng(params.random_state, static_cast<std::uint64_t>(tree_index), 0U, 0U,
                       0x51A57U);
    const std::uint64_t key = key_rng.next_u64();
    float* qg = sym.q_g.data();
    float* qh = sym.q_h.data();
    std::uint64_t* qw = sym.q_w.data();
    const unsigned cb = qhist_width(static_cast<std::uint64_t>(n_root));
    const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
    std::vector<std::uint64_t> chunk_sg(n_chunks);
    std::vector<std::uint64_t> chunk_sh(n_chunks);
    int bits = sym.qcfg.bits;
    for (;;) {
        const double qg_max = std::ldexp(1.0, bits - 1) - 1.0;
        const double qh_max = std::ldexp(1.0, bits) - 1.0;
        const double gs = qhist_step(gmax, qg_max);
        const double hs = qhist_step(hmax, qh_max);
        const double inv_gs = 1.0 / gs;
        const double inv_hs = 1.0 / hs;
        // Levels: qg / qh as dequantized floats; q_w holds (|g level| | h level << 32) until the
        // layout is known. Per-chunk integer sums (exact, so the reduction order does not matter).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                          \
    num_threads(n_threads) if (n_threads > 1 && n_chunks > 1U && n_root >= 32768U)
#endif
        for (std::ptrdiff_t cs = 0; cs < static_cast<std::ptrdiff_t>(n_chunks); ++cs) {
            const auto c = static_cast<std::size_t>(cs);
            const std::size_t t0 = c * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, n_root);
            std::uint64_t sg = 0U;
            std::uint64_t sh = 0U;
            for (std::size_t t = t0; t < t1; ++t) {
                const std::uint64_t r = is_contiguous ? t : rows[t];
                const double u = qhist_uniform(key, 2U * r);
                const double v = qhist_uniform(key, 2U * r + 1U);
                // inv_gs is a power of two, so g * inv_gs is exact; floor(x + u) rounds x up with
                // probability frac(x): E[q] = x.
                const double xg = static_cast<double>(g_seq[t]) * inv_gs;
                const double xh = static_cast<double>(h_seq[t]) * inv_hs;
                const double fg = std::min(std::max(std::floor(xg + u), -qg_max), qg_max);
                const double fh = std::min(std::max(std::floor(xh + v), 0.0), qh_max);
                const auto ag = static_cast<std::uint64_t>(std::fabs(fg));
                const auto ih = static_cast<std::uint64_t>(fh);
                sg += ag;
                sh += ih;
                qg[t] = static_cast<float>(fg * gs);
                qh[t] = static_cast<float>(fh * hs);
            }
            chunk_sg[c] = sg;
            chunk_sh[c] = sh;
        }
        std::uint64_t sum_g = 0U;
        std::uint64_t sum_h = 0U;
        for (std::size_t c = 0U; c < n_chunks; ++c) {
            sum_g += chunk_sg[c];
            sum_h += chunk_sh[c];
        }
        const unsigned hb = unit ? 0U : qhist_width(sum_h);
        const unsigned gb = qhist_width(sum_g) + 1U;
        const bool fits = cb + hb + gb <= 64U;
        if (!fits && sym.qcfg.auto_bits && sym.qcfg.int_kernels && bits > 2) {
            --bits;
            continue;
        }
        sym.q_bits = bits;
        sym.q_gs = gs;
        sym.q_hs = hs;
        sym.q_hshift = cb;
        sym.q_gshift = cb + hb;
        sym.q_int = sym.qcfg.int_kernels && fits;
        if (sym.q_int) {
            const unsigned hsh = sym.q_hshift;
            const unsigned gsh = sym.q_gshift;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                          \
    num_threads(n_threads) if (n_threads > 1 && n_chunks > 1U && n_root >= 32768U)
#endif
            for (std::ptrdiff_t ts = 0; ts < static_cast<std::ptrdiff_t>(n_root); ++ts) {
                const auto t = static_cast<std::size_t>(ts);
                // Exact: qg[t] is a small integer times the power of two gs.
                const auto ig = static_cast<std::int64_t>(static_cast<double>(qg[t]) * inv_gs);
                const auto ih = static_cast<std::uint64_t>(static_cast<double>(qh[t]) * inv_hs);
                qw[t] = (static_cast<std::uint64_t>(ig) << gsh) + (unit ? 0U : (ih << hsh)) + 1U;
            }
        }
        if (sym.qcfg.trace) {
            std::fprintf(stderr, "qhist tree=%zu n=%zu bits=%d int=%d widths=%u/%u/%u\n",
                         tree_index, n_root, bits, sym.q_int ? 1 : 0, cb, hb, gb);
        }
        return;
    }
}

// MITER_EXP_MVS rule=se: the runner-up of a level (best axis / categorical split on another
// feature than the winner's), offered in the scan order.
struct MvsRuleCands {
    bool on = false;
    double g1 = -std::numeric_limits<double>::infinity();
    double g2 = -std::numeric_limits<double>::infinity();
    bool cat1 = false;
    bool cat2 = false;
    AxisSplitCandidate a1, a2;
    CatSplitCandidate c1, c2;
    void reset() noexcept { g1 = g2 = -std::numeric_limits<double>::infinity(); }
    void offer(const AxisSplitCandidate& c) noexcept {
        if (!on || !c.valid) {
            return;
        }
        if (c.gain > g1) {
            g2 = g1;
            cat2 = cat1;
            a2 = a1;
            c2 = c1;
            g1 = c.gain;
            cat1 = false;
            a1 = c;
        } else if (c.gain > g2) {
            g2 = c.gain;
            cat2 = false;
            a2 = c;
        }
    }
    void offer(const CatSplitCandidate& c) noexcept {
        if (!on || !c.valid) {
            return;
        }
        if (c.gain > g1) {
            g2 = g1;
            cat2 = cat1;
            a2 = a1;
            c2 = c1;
            g1 = c.gain;
            cat1 = true;
            c1 = c;
        } else if (c.gain > g2) {
            g2 = c.gain;
            cat2 = true;
            c2 = c;
        }
    }
};

// rule=se check of one level, after the rows were advanced by the winning split (leaf_ids = parent
// leaf * 2 + side, leaf_g / leaf_h = the children's weighted sums). Returns false when the gain gap
// to the runner-up is below z * its sampling SE. Chunked reduction in fixed order keeps 1 == 4
// threads bit-identical.
bool mvs_rule_level_ok(const Dataset& ds, TreeWorkspace& ws, std::size_t n_root,
                       std::size_t n_parents, const double* leaf_g, const double* leaf_h,
                       const SymSplitChoice& choice, NodeKind ru_kind, const AxisSplitCandidate& ra,
                       const CatSplitCandidate& rc, const ObliqueSplitCandidate& ro,
                       const CtrSplitCandidate& rctr, double ru_gain, const CtrGrowContext* ctr_ctx,
                       double lam, double z, double tau, int n_threads) {
    const std::size_t n = ds.n_rows();
    const std::size_t nc = n_parents * 4U;                   // (parent, best side, runner side)
    const std::size_t stride_acc = nc * 3U + n_parents * 4U; // <= 2048 for max_depth <= 8
    const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
    const bool par = (n_threads > 1 && n_chunks > 1U && n_root >= 32768U);
    if (par) {
        ws.sym.mvs_rule_acc.resize(n_chunks * stride_acc);
    }

    const std::uint32_t* rows = ws.row_indices.data();
    const std::uint8_t* leaf_ids = ws.sym.leaf_ids.data();
    const float* g_seq = ws.g_ordered.data();
    const float* h_seq = ws.h_ordered.data();
    const double* qgg = ws.mvs_qgg.data();
    const double* qgh = ws.mvs_qgh.data();
    const double* qhh = ws.mvs_qhh.data();

    double total_acc[2048] = {};
    auto run_all = [&](auto pred) noexcept {
        if (par) {
            double* base = ws.sym.mvs_rule_acc.data();
            [[maybe_unused]] const int nt = n_threads; // a local: MSVC's OpenMP cannot see captures
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                const auto cu = static_cast<std::size_t>(c);
                const std::size_t r0 = cu * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                double* buf = base + cu * stride_acc;
                std::fill_n(buf, stride_acc, 0.0);
                double* sgg = buf;
                double* sgh = sgg + nc;
                double* shh = sgh + nc;
                double* rg = shh + nc;
                double* rh = rg + n_parents * 2U;
                for (std::size_t t = r0; t < r1; ++t) {
                    const std::size_t sp = pred(t) ? 0U : 1U;
                    const std::size_t lid = leaf_ids[t];
                    const std::size_t par_i = lid >> 1U;
                    const std::size_t cell = lid * 2U + sp;
                    sgg[cell] += qgg[t];
                    sgh[cell] += qgh[t];
                    shh[cell] += qhh[t];
                    rg[par_i * 2U + sp] += static_cast<double>(g_seq[t]);
                    rh[par_i * 2U + sp] += static_cast<double>(h_seq[t]);
                }
            }
            for (std::size_t c = 0U; c < n_chunks; ++c) {
                const double* buf = base + c * stride_acc;
                for (std::size_t i = 0U; i < stride_acc; ++i) {
                    total_acc[i] += buf[i];
                }
            }
        } else {
            double chunk_buf[2048];
            for (std::size_t c = 0U; c < n_chunks; ++c) {
                const std::size_t r0 = c * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                std::fill_n(chunk_buf, stride_acc, 0.0);
                double* sgg = chunk_buf;
                double* sgh = sgg + nc;
                double* shh = sgh + nc;
                double* rg = shh + nc;
                double* rh = rg + n_parents * 2U;
                for (std::size_t t = r0; t < r1; ++t) {
                    const std::size_t sp = pred(t) ? 0U : 1U;
                    const std::size_t lid = leaf_ids[t];
                    const std::size_t par_i = lid >> 1U;
                    const std::size_t cell = lid * 2U + sp;
                    sgg[cell] += qgg[t];
                    sgh[cell] += qgh[t];
                    shh[cell] += qhh[t];
                    rg[par_i * 2U + sp] += static_cast<double>(g_seq[t]);
                    rh[par_i * 2U + sp] += static_cast<double>(h_seq[t]);
                }
                for (std::size_t i = 0U; i < stride_acc; ++i) {
                    total_acc[i] += chunk_buf[i];
                }
            }
        }
    };

    if (ru_kind == NodeKind::Axis) {
        const std::uint32_t f = ra.feature;
        const std::uint8_t* col = ds.bins_col_major().data() + static_cast<std::size_t>(f) * n;
        const auto& binner = ds.binner(f);
        const std::uint8_t thr_bin = ra.bin_idx;
        if (!binner.has_nan) {
            run_all(
                [col, rows, thr_bin](std::size_t t) noexcept { return col[rows[t]] <= thr_bin; });
        } else {
            const std::uint8_t nan_bin = binner.nan_bin();
            const bool nan_left = ra.nan_go_left;
            run_all([col, rows, thr_bin, nan_bin, nan_left](std::size_t t) noexcept {
                const std::uint8_t b = col[rows[t]];
                return (b == nan_bin) ? nan_left : (b <= thr_bin);
            });
        }
    } else if (ru_kind == NodeKind::Categorical) {
        const std::uint8_t* col =
            ds.bins_col_major().data() + static_cast<std::size_t>(rc.feature) * n;
        const CatBitset bs = rc.left_bitset;
        run_all(
            [col, rows, &bs](std::size_t t) noexcept { return cat_bitset_test(bs, col[rows[t]]); });
    } else if (ru_kind == NodeKind::Ctr) {
        const std::uint8_t* win_bins = ctr_ctx->state->win_ctr_bins.data();
        const std::uint8_t win_b = rctr.bin_idx;
        run_all(
            [win_bins, rows, win_b](std::size_t t) noexcept { return win_bins[rows[t]] <= win_b; });
    } else {
        const std::int16_t* codes_base = ds.codes_col_major().data();
        if (ro.k <= 3U) {
            const std::int16_t* c0 = codes_base + static_cast<std::size_t>(ro.num_indices[0]) * n;
            const std::int16_t* c1 = codes_base + static_cast<std::size_t>(ro.num_indices[1]) * n;
            const std::int16_t* c2 =
                (ro.k == 3U) ? (codes_base + static_cast<std::size_t>(ro.num_indices[2]) * n) : c0;
            const std::int32_t w0 = ro.weights[0];
            const std::int32_t w1 = ro.weights[1];
            const std::int32_t w2 = (ro.k == 3U) ? ro.weights[2] : 0;
            const auto thr = static_cast<std::int32_t>(ro.threshold);
            const bool nan_left = ro.nan_go_left;
            run_all([c0, c1, c2, rows, w0, w1, w2, thr, nan_left](std::size_t t) noexcept {
                const std::size_t idx = rows[t];
                const std::int16_t x0 = c0[idx];
                const std::int16_t x1 = c1[idx];
                const std::int16_t x2 = c2[idx];
                if (x0 == kQ16SignedNanCode || x1 == kQ16SignedNanCode || x2 == kQ16SignedNanCode) {
                    return nan_left;
                }
                return (w0 * x0 + w1 * x1 + w2 * x2) < thr;
            });
        } else {
            const std::int64_t thr = ro.threshold;
            const bool nan_left = ro.nan_go_left;
            run_all([codes_base, n, rows, &ro, thr, nan_left](std::size_t t) noexcept {
                const std::size_t idx = rows[t];
                std::int64_t acc = 0;
                for (std::uint8_t q = 0; q < ro.k; ++q) {
                    const std::int16_t x =
                        codes_base[static_cast<std::size_t>(ro.num_indices[q]) * n + idx];
                    if (x == kQ16SignedNanCode) {
                        return nan_left;
                    }
                    acc += static_cast<std::int64_t>(ro.weights[q]) * static_cast<std::int64_t>(x);
                }
                return acc < thr;
            });
        }
    }

    const double* sgg = total_acc;
    const double* sgh = sgg + nc;
    const double* shh = sgh + nc;
    const double* rg = shh + nc;
    const double* rh = rg + n_parents * 2U;

    const double inv_db = (choice.kind == NodeKind::Ctr) ? (1.0 / choice.ctr.denom) : 1.0;
    const double inv_dr = (ru_kind == NodeKind::Ctr) ? (1.0 / rctr.denom) : 1.0;
    const double diff_inv = inv_dr - inv_db;

    double var = 0.0;
    for (std::size_t par_i = 0U; par_i < n_parents; ++par_i) {
        const double pg = leaf_g[par_i * 2U] + leaf_g[par_i * 2U + 1U];
        const double ph = leaf_h[par_i * 2U] + leaf_h[par_i * 2U + 1U];
        const double pd = ph + lam;
        const double pv = (pd > 0.0) ? (pg / pd) : 0.0;
        for (std::size_t s = 0U; s < 2U; ++s) {
            const std::size_t bl = par_i * 2U + s;
            const double bd = leaf_h[bl] + lam;
            const double bv = (bd > 0.0) ? leaf_g[bl] / bd : 0.0;
            for (std::size_t sp = 0U; sp < 2U; ++sp) {
                const std::size_t rl = par_i * 2U + sp;
                const double rd = rh[rl] + lam;
                const double rv = (rd > 0.0) ? rg[rl] / rd : 0.0;
                const double a = 2.0 * (inv_db * bv - inv_dr * rv + diff_inv * pv);
                const double c = -(inv_db * bv * bv - inv_dr * rv * rv + diff_inv * pv * pv);
                const std::size_t cell = bl * 2U + sp;
                var += a * a * sgg[cell] + 2.0 * a * c * sgh[cell] + c * c * shh[cell];
            }
        }
    }
    const double zse = z * std::sqrt(std::max(var, 0.0));
    const double gap = choice.gain - ru_gain;
    return gap >= zse || zse <= tau * choice.gain;
}

} // namespace

void SymmetricWorkspace::prepare(const Dataset& ds, const Params& params) {
    const std::size_t n = ds.n_rows();
    samp_codes.clear();
    samp_codes_stride = 0U;
    compact_trees = compact_trees_enabled();
    const int d = (params.max_depth > 0) ? params.max_depth : 6;
    max_depth = static_cast<std::size_t>(std::clamp(d, 1, 8));
    max_level_leaves = std::size_t{1} << (max_depth - 1U);
    max_prev_leaves = max_level_leaves / 2U;
    max_threads = static_cast<std::size_t>(std::max(resolve_num_threads(params.n_jobs), 1));
    max_chunks = (n + kDetChunkRows - 1U) / kDetChunkRows;

    leaf_ids.resize(n);
    oblique_thread_hists.resize(max_threads * max_level_leaves *
                                (static_cast<std::size_t>(kObliqueBins) + 1U));
    // Grouped histograms: 4 per thread (oblique pass2 and axis/cat features).
    multi_hists.resize(max_threads * 4U * max_level_leaves *
                       (static_cast<std::size_t>(kObliqueBins) + 1U));
    axis_multi_hists.resize(max_threads * 4U * max_level_leaves * 256U);
    const std::size_t wave_slots = (max_chunks > 1U) ? std::min(max_chunks, kWaveChunks) : 0U;
    wave_hists.resize(wave_slots * max_level_leaves * 256U);

    // Build EFB bundles FIRST so bundled member features do not reserve unused slots in
    // prev_axis_hists.
    std::size_t total_bins = 0U;
    build_efb_bundles(ds, params, *this, total_bins);

    const std::size_t p_feat = ds.n_features();
    prev_axis_offsets.assign(p_feat, 0U);
    for (std::size_t f = 0U; f < p_feat; ++f) {
        if (!efb_bundle_of.empty() && efb_bundle_of[f] >= 0) {
            continue;
        }
        prev_axis_offsets[f] = total_bins;
        if (ds.feature_kinds()[f] == FeatureKind::Categorical) {
            const std::uint16_t nc = ds.cat_encoder(f).num_codes();
            if (nc >= 2U) {
                total_bins += static_cast<std::size_t>(nc);
            }
        } else {
            const auto& binner = ds.binner(f);
            if (binner.num_bins >= 2U || binner.has_nan) {
                total_bins +=
                    static_cast<std::size_t>(binner.num_bins) + (binner.has_nan ? 1U : 0U);
            }
        }
    }
    prev_axis_total_bins = total_bins;
    // Previous-level histograms for subtraction, up to 256 MiB (was 2M bins = 48 MiB, which turned
    // subtraction off from about 245 features x 255 bins at depth 6).
    constexpr std::size_t kAxisPrevBytes = std::size_t{256} << 20U;
    use_axis_sub = (max_prev_leaves > 0U) && (prev_axis_total_bins > 0U) &&
                   (prev_axis_total_bins * max_prev_leaves * sizeof(HistBin) <= kAxisPrevBytes);
    if (use_axis_sub) {
        prev_axis_hists.resize(prev_axis_total_bins * max_prev_leaves);
        const std::size_t max_small = n / 2U + 1U;
        small_rows.resize(max_small);
        small_pairs.resize(max_small);
        small_g.resize(max_small);
        small_h.resize(max_small);
        chunk_small_counts.resize(max_chunks);
        chunk_small_offs.resize(max_chunks + 1U);
    } else {
        prev_axis_hists.resize(0);
        small_rows.resize(0);
        small_pairs.resize(0);
        small_g.resize(0);
        small_h.resize(0);
        chunk_small_counts.clear();
        chunk_small_offs.clear();
    }

    qcfg = qhist_config_from_env();
    q_int = false;
    if (qcfg.bits > 0) {
        q_axis.resize(axis_multi_hists.size());
        q_prev.resize(prev_axis_hists.size());
        q_obl.resize(multi_hists.size());
        q_obl1.resize(oblique_thread_hists.size());
        small_qw.resize(small_g.size());
        q_efb.resize(efb_hists.size());
        q_wave.resize(wave_hists.size());
    }

    const std::size_t final_leaves = std::size_t{1} << max_depth;
    chunk_leaf_g.resize(max_chunks * final_leaves);
    chunk_leaf_h.resize(max_chunks * final_leaves);
    chunk_leaf_c.resize(max_chunks * final_leaves);
}

Tree grow_symmetric_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                         std::size_t tree_index, TreeWorkspace& ws, std::size_t n_root,
                         bool bagging, double* train_scores, const CtrGrowContext* ctr_ctx) {
    const std::size_t n = ds.n_rows();
    SymmetricWorkspace& sym = ws.sym;
    const std::size_t depth_limit = sym.max_depth;
    const std::uint32_t* rows = ws.row_indices.data();
    const bool is_contiguous = !bagging;

    const float* g_seq = g;
    const float* h_seq = h;
    if (bagging) {
        if (!ws.mvs_pre_gathered) {
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::uint32_t r = rows[t];
                ws.g_ordered[t] = g[r];
                ws.h_ordered[t] = h[r];
            }
        }
        g_seq = ws.g_ordered.data();
        h_seq = ws.h_ordered.data();
    }
    const float* g_exact = g_seq;
    const float* h_exact = h_seq;
    sym.q_int = false;
    if (sym.qcfg.bits > 0 && n_root > 0U) {
        qhist_quantize(
            sym, g_seq, h_seq, rows, is_contiguous, n_root, params, tree_index,
            std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads)));
        g_seq = sym.q_g.data();
        h_seq = sym.q_h.data();
    }

    std::uint8_t* leaf_ids = sym.leaf_ids.data();
    std::memset(static_cast<void*>(leaf_ids), 0, n_root * sizeof(std::uint8_t));

    double leaf_g[kSymMaxLeaves] = {};
    double leaf_h[kSymMaxLeaves] = {};
    std::int32_t leaf_c[kSymMaxLeaves] = {};
    {
        const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
        const int n_threads =
            std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));
        if (n_threads > 1 && n_chunks > 1U && n_root >= 32768U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                const auto cu = static_cast<std::size_t>(c);
                const std::size_t r0 = cu * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                double gs = 0.0;
                double hs = 0.0;
                for (std::size_t t = r0; t < r1; ++t) {
                    gs += static_cast<double>(g_seq[t]);
                    hs += static_cast<double>(h_seq[t]);
                }
                ws.chunk_g[cu] = gs;
                ws.chunk_h[cu] = hs;
            }
        } else {
            for (std::size_t c = 0; c < n_chunks; ++c) {
                const std::size_t r0 = c * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                double gs = 0.0;
                double hs = 0.0;
                for (std::size_t t = r0; t < r1; ++t) {
                    gs += static_cast<double>(g_seq[t]);
                    hs += static_cast<double>(h_seq[t]);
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
        leaf_g[0] = gs;
        leaf_h[0] = hs;
        leaf_c[0] = static_cast<std::int32_t>(n_root);
        bool all_one = (hs == static_cast<double>(n_root));
        if (all_one) {
            for (std::size_t t = 0U; t < n_root; ++t) {
                if (h_seq[t] != 1.0f) {
                    all_one = false;
                    break;
                }
            }
        }
        sym.unit_h = all_one;
    }

    const std::uint8_t* bins_base = ds.bins_col_major().data();
    const std::size_t p_num = ds.n_num_features();
    const std::int16_t* codes_base = (p_num > 0U) ? ds.codes_col_major().data() : nullptr;

    std::array<SymSplitChoice, 8> level_splits{};
    std::vector<CtrProjection> used_projs;
    const bool allow_ctr =
        (ctr_ctx != nullptr && ctr_ctx->state != nullptr && ctr_ctx->model != nullptr &&
         ctr_ctx->state->effective_max_complexity > 0 && ds.n_cat_features() > 0U);
    std::size_t actual_depth = 0U;
    const double lam = params.lambda_l2;
    const double min_h = params.min_sum_hessian_in_leaf;
    const std::int32_t min_c = params.min_data_in_leaf;
    const double min_gain = params.min_gain_to_split;
    const int n_threads =
        std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));
    MvsRuleCands rule;
    rule.on = ws.mvs_pre_gathered && mvs_flags().rule_se;
    std::vector<double> saved_cat_gain;
    if (rule.on && allow_ctr) {
        saved_cat_gain = ctr_ctx->state->cat_split_gain;
    }

    for (std::size_t d = 0U; d < depth_limit; ++d) {
        if (n_root < 2U) {
            break;
        }
        const std::size_t n_leaves = std::size_t{1} << d;
        double total_h = 0.0;
        double parent_score[kSymMaxLeaves] = {};
        for (std::size_t l = 0; l < n_leaves; ++l) {
            total_h += leaf_h[l];
            if (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0) {
                parent_score[l] = (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam);
            }
        }

        SymSplitChoice choice;
        rule.reset();
        const auto& active_num = ws.layout.active_num_features;
        const std::size_t n_num_act = active_num.size();
        const auto& active_cat = ws.layout.active_cat_features;
        const std::size_t n_cat_act = active_cat.size();
        std::uint8_t small_bit[kSymMaxLeaves / 2U] = {};
        std::size_t n_small = 0U;
        if (d >= 1U && sym.use_axis_sub && (n_num_act + n_cat_act > 0U)) {
            n_small = collect_small_pair_rows(leaf_ids, rows, n_root, is_contiguous, g_seq, h_seq,
                                              leaf_c, n_leaves, n_threads, sym, small_bit);
        }

        // 1. Axis-aligned numeric splits (bundled features first: one pass per bundle).
        if (n_num_act > 0U && !sym.efb_bundles.empty()) {
            for (std::size_t bi = 0U; bi < sym.efb_bundles.size(); ++bi) {
                const auto& bun = sym.efb_bundles[bi];
                bool any_active = false;
                for (const std::uint32_t f : bun.members) {
                    any_active =
                        any_active || std::binary_search(active_num.begin(), active_num.end(), f);
                }
                if (!any_active) {
                    continue;
                }
                HistBin* prev_b =
                    sym.use_axis_sub
                        ? (sym.prev_axis_hists.data() + bun.prev_offset * sym.max_prev_leaves)
                        : nullptr;
                build_sym_feature_hist(sym.efb_cols.data() + bi * n, rows, n_root, is_contiguous,
                                       leaf_ids, g_seq, h_seq, d, depth_limit, n_leaves, bun.n_bins,
                                       true, n_threads, n_small, small_bit, sym,
                                       sym.efb_hists.data() + bi * sym.max_level_leaves * 256U,
                                       prev_b);
            }
        }
        if (n_num_act == 1U) {
            HistBin* hist_f = sym.axis_multi_hists.data();
            const bool allow_wave = (n_num_act == 1U);
            for (const std::uint32_t f : active_num) {
                const std::uint16_t nb = ws.layout.num_regular_bins[f];
                const bool has_nan = ws.layout.has_nan[f] != 0U;
                const std::size_t stride = static_cast<std::size_t>(nb) + (has_nan ? 1U : 0U);
                HistBin* prev_f = sym.use_axis_sub
                                      ? (sym.prev_axis_hists.data() +
                                         sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                      : nullptr;
                const std::uint8_t* col = bins_base + static_cast<std::size_t>(f) * n;
                if (!sym.efb_bundle_of.empty() && sym.efb_bundle_of[f] >= 0) {
                    expand_efb_member(sym, f, stride, n_leaves, leaf_g, leaf_h, leaf_c, hist_f);
                } else {
                    build_sym_feature_hist(col, rows, n_root, is_contiguous, leaf_ids, g_seq, h_seq,
                                           d, depth_limit, n_leaves, stride, allow_wave, n_threads,
                                           n_small, small_bit, sym, hist_f, prev_f, leaf_c);
                }
                const AxisSplitCandidate c = scan_sym_axis_feature(
                    ds, f, nb, has_nan, n_leaves, hist_f, leaf_g, leaf_h, leaf_c, parent_score,
                    total_h, lam, min_h, min_c, min_gain, params, tree_index, static_cast<int>(d),
                    choice.axis.gain);
                rule.offer(c);
                if (c.valid && c.gain > choice.axis.gain) {
                    choice.axis = c;
                }
            }
        } else if (n_num_act > 1U) {
            // Up to kAxisGroup consecutive regular features share one sweep over the rows
            // (build_sym_feature_hist_group, identical sums); an EFB member expands from its
            // bundle on its own. Candidates are compared in feature order, as before.
            constexpr std::size_t kAxisGroup = 4U;
            const auto is_efb = [&sym](std::uint32_t f) {
                return !sym.efb_bundle_of.empty() && sym.efb_bundle_of[f] >= 0;
            };
            const bool par = n_threads > 1 && n_root * n_num_act >= 20000U;
            // In parallel, the group size never raises the per-thread work (hist_group_size); EFB
            // members are cheap single tasks and are not counted.
            std::size_t n_reg = 0U;
            for (const std::uint32_t f : active_num) {
                n_reg += is_efb(f) ? 0U : 1U;
            }
            const std::size_t grp =
                par ? hist_group_size(n_reg, static_cast<std::size_t>(n_threads)) : kAxisGroup;
            std::vector<std::pair<std::size_t, std::size_t>> groups;
            for (std::size_t i = 0; i < n_num_act;) {
                std::size_t len = 1U;
                if (!is_efb(active_num[i])) {
                    while (len < grp && i + len < n_num_act && !is_efb(active_num[i + len])) {
                        ++len;
                    }
                }
                groups.emplace_back(i, len);
                i += len;
            }
            const std::size_t hist_cap = sym.max_level_leaves * 256U;
            std::vector<AxisSplitCandidate> cand_res(n_num_act);
            const auto run_group = [&](std::size_t gidx, HistBin* bufs,
                                       double floor_gain) noexcept {
                const std::size_t i0 = groups[gidx].first;
                const std::size_t len = groups[gidx].second;
                std::size_t strides[kAxisGroup] = {};
                const std::uint8_t* cols[kAxisGroup] = {};
                HistBin* hist_fs[kAxisGroup] = {};
                HistBin* prev_fs[kAxisGroup] = {};
                for (std::size_t gi = 0; gi < len; ++gi) {
                    const std::uint32_t f = active_num[i0 + gi];
                    const bool has_nan = ws.layout.has_nan[f] != 0U;
                    strides[gi] = static_cast<std::size_t>(ws.layout.num_regular_bins[f]) +
                                  (has_nan ? 1U : 0U);
                    cols[gi] = bins_base + static_cast<std::size_t>(f) * n;
                    hist_fs[gi] = bufs + gi * hist_cap;
                    prev_fs[gi] = sym.use_axis_sub
                                      ? (sym.prev_axis_hists.data() +
                                         sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                      : nullptr;
                }
                if (is_efb(active_num[i0])) {
                    expand_efb_member(sym, active_num[i0], strides[0], n_leaves, leaf_g, leaf_h,
                                      leaf_c, hist_fs[0]);
                } else {
                    build_sym_feature_hist_group(
                        len, cols, strides, hist_fs, prev_fs, rows, n_root, is_contiguous, leaf_ids,
                        g_seq, h_seq, d, depth_limit, n_leaves, n_small, small_bit, sym, leaf_c);
                }
                for (std::size_t gi = 0; gi < len; ++gi) {
                    const std::uint32_t f = active_num[i0 + gi];
                    const AxisSplitCandidate c = scan_sym_axis_feature(
                        ds, f, ws.layout.num_regular_bins[f], ws.layout.has_nan[f] != 0U, n_leaves,
                        hist_fs[gi], leaf_g, leaf_h, leaf_c, parent_score, total_h, lam, min_h,
                        min_c, min_gain, params, tree_index, static_cast<int>(d), floor_gain);
                    cand_res[i0 + gi] = c;
                    if (!par && c.valid && c.gain > floor_gain) {
                        floor_gain = c.gain;
                    }
                }
                return floor_gain;
            };
            if (par) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                for (std::ptrdiff_t gs = 0; gs < static_cast<std::ptrdiff_t>(groups.size()); ++gs) {
#ifdef _OPENMP
                    const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
                    const std::size_t tid = 0U;
#endif
                    (void)run_group(static_cast<std::size_t>(gs),
                                    sym.axis_multi_hists.data() + tid * kAxisGroup * hist_cap,
                                    -std::numeric_limits<double>::infinity());
                }
            } else {
                double floor_gain = -std::numeric_limits<double>::infinity();
                for (std::size_t gidx = 0; gidx < groups.size(); ++gidx) {
                    floor_gain = run_group(gidx, sym.axis_multi_hists.data(), floor_gain);
                }
            }
            for (const AxisSplitCandidate& c : cand_res) {
                rule.offer(c);
                if (c.valid && c.gain > choice.axis.gain) {
                    choice.axis = c;
                }
            }
        }
        if (n_num_act > 0U) {
            if (choice.axis.valid) {
                choice.kind = NodeKind::Axis;
                choice.gain = choice.axis.gain;
                choice.valid = true;
            }
        }

        // 2. Categorical K1 splits.
        if (n_cat_act > 0U) {
            if (n_threads > 1 && n_cat_act >= 2U && n_root * n_cat_act >= 20000U) {
                std::vector<CatSplitCandidate> cand_res(n_cat_act);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                for (std::ptrdiff_t idx_s = 0; idx_s < static_cast<std::ptrdiff_t>(n_cat_act);
                     ++idx_s) {
                    const auto idx = static_cast<std::size_t>(idx_s);
                    const std::uint32_t f = active_cat[idx];
                    const std::uint16_t nb = ws.layout.num_regular_bins[f];
#ifdef _OPENMP
                    const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
                    const std::size_t tid = 0U;
#endif
                    HistBin* hist_f =
                        sym.axis_multi_hists.data() + tid * 4U * sym.max_level_leaves * 256U;
                    HistBin* prev_f = sym.use_axis_sub
                                          ? (sym.prev_axis_hists.data() +
                                             sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                          : nullptr;
                    const std::uint8_t* col = bins_base + static_cast<std::size_t>(f) * n;
                    build_sym_feature_hist(col, rows, n_root, is_contiguous, leaf_ids, g_seq, h_seq,
                                           d, depth_limit, n_leaves, nb, false, 1, n_small,
                                           small_bit, sym, hist_f, prev_f, leaf_c);
                    cand_res[idx] =
                        scan_sym_cat_feature(f, nb, n_leaves, hist_f, leaf_g, leaf_h, leaf_c,
                                             total_h, lam, min_h, min_c, min_gain, params);
                }
                for (const CatSplitCandidate& c : cand_res) {
                    rule.offer(c);
                    if (c.valid && c.gain > choice.cat.gain) {
                        choice.cat = c;
                    }
                }
            } else {
                HistBin* hist_f = sym.axis_multi_hists.data();
                const bool allow_wave = (n_cat_act == 1U);
                for (const std::uint32_t f : active_cat) {
                    const std::uint16_t nb = ws.layout.num_regular_bins[f];
                    HistBin* prev_f = sym.use_axis_sub
                                          ? (sym.prev_axis_hists.data() +
                                             sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                          : nullptr;
                    const std::uint8_t* col = bins_base + static_cast<std::size_t>(f) * n;
                    build_sym_feature_hist(col, rows, n_root, is_contiguous, leaf_ids, g_seq, h_seq,
                                           d, depth_limit, n_leaves, nb, allow_wave, n_threads,
                                           n_small, small_bit, sym, hist_f, prev_f, leaf_c);
                    const CatSplitCandidate c =
                        scan_sym_cat_feature(f, nb, n_leaves, hist_f, leaf_g, leaf_h, leaf_c,
                                             total_h, lam, min_h, min_c, min_gain, params);
                    rule.offer(c);
                    if (c.valid && c.gain > choice.cat.gain) {
                        choice.cat = c;
                    }
                }
            }
            if (choice.cat.valid && (!choice.valid || choice.cat.gain > choice.gain)) {
                choice.kind = NodeKind::Categorical;
                choice.gain = choice.cat.gain;
                choice.valid = true;
            }
        }

        // 3. Oblique R_uni splits.
        const bool allow_oblique =
            (params.m_mult > 0) &&
            (params.oblique_max_depth < 0 || static_cast<int>(d) <= params.oblique_max_depth) &&
            (ws.oblique.cur_m > 0U);
        if (allow_oblique && ws.mvs_pre_gathered && !ws.mvs_codes.empty()) {
            // MITER_EXP_MVS: the sample's codes are gathered into a contiguous matrix per tree.
            const bool sampled = params.oblique_sample_rows > 0 &&
                                 n_root > static_cast<std::size_t>(params.oblique_sample_rows);
            const std::int16_t* cc = ws.mvs_codes.data();
            if (d == 0U) {
                sym.samp_codes_stride = 0U; // a new sample: the strided codes are gathered again
            }
            choice.oblique =
                sampled
                    ? find_sym_oblique_split_sampled(ds, rows, n_root, true, leaf_ids, n_leaves,
                                                     g_seq, h_seq, leaf_g, leaf_h, leaf_c,
                                                     parent_score, tree_index, static_cast<int>(d),
                                                     params, ws.oblique, sym, cc, n_root)
                    : find_sym_oblique_split(ds, rows, n_root, true, leaf_ids, n_leaves, g_seq,
                                             h_seq, leaf_g, leaf_h, leaf_c, parent_score,
                                             tree_index, static_cast<int>(d), params, ws.oblique,
                                             sym, cc, n_root);
            if (choice.oblique.valid && (!choice.valid || choice.oblique.gain > choice.gain)) {
                choice.kind = NodeKind::Oblique;
                choice.gain = choice.oblique.gain;
                choice.valid = true;
            }
        } else if (allow_oblique) {
            const bool sampled = params.oblique_sample_rows > 0 &&
                                 n_root > static_cast<std::size_t>(params.oblique_sample_rows);
            choice.oblique =
                sampled
                    ? find_sym_oblique_split_sampled(ds, rows, n_root, is_contiguous, leaf_ids,
                                                     n_leaves, g_seq, h_seq, leaf_g, leaf_h, leaf_c,
                                                     parent_score, tree_index, static_cast<int>(d),
                                                     params, ws.oblique, sym)
                    : find_sym_oblique_split(ds, rows, n_root, is_contiguous, leaf_ids, n_leaves,
                                             g_seq, h_seq, leaf_g, leaf_h, leaf_c, parent_score,
                                             tree_index, static_cast<int>(d), params, ws.oblique,
                                             sym);
            if (choice.oblique.valid && (!choice.valid || choice.oblique.gain > choice.gain)) {
                choice.kind = NodeKind::Oblique;
                choice.gain = choice.oblique.gain;
                choice.valid = true;
            }
        }

        // 4. Online ordered CTR splits (singles & dynamic category/numeric combinations).
        if (allow_ctr && n_cat_act > 0U) {
            choice.ctr = find_sym_ctr_split(
                ds, active_cat, used_projs, leaf_ids, rows, n_root, is_contiguous, n_leaves, g_seq,
                h_seq, leaf_g, leaf_h, leaf_c, parent_score, lam, min_h, min_c, min_gain, params,
                tree_index, d, depth_limit, n_small,
                (d >= 1U && sym.use_axis_sub) ? small_bit : nullptr, n_threads, sym, *ctr_ctx);
            if (choice.ctr.valid && (!choice.valid || choice.ctr.gain > choice.gain)) {
                choice.kind = NodeKind::Ctr;
                choice.gain = choice.ctr.gain;
                choice.valid = true;
            }
        }

        if (!choice.valid) {
            break;
        }

        const std::size_t next_leaves = n_leaves * 2U;
        if (choice.kind == NodeKind::Axis) {
            const std::uint8_t* col = bins_base + static_cast<std::size_t>(choice.axis.feature) * n;
            const auto& binner = ds.binner(choice.axis.feature);
            const std::uint8_t thr_bin = choice.axis.bin_idx;
            if (!binner.has_nan) {
                advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                                   h_seq, leaf_g, leaf_h, leaf_c,
                                   [col, rows, is_contiguous, thr_bin](std::size_t t) noexcept {
                                       return col[is_contiguous ? t : rows[t]] <= thr_bin;
                                   });
            } else {
                const std::uint8_t nan_bin = binner.nan_bin();
                const bool nan_left = choice.axis.nan_go_left;
                advance_sym_leaves(
                    choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq, leaf_g,
                    leaf_h, leaf_c,
                    [col, rows, is_contiguous, thr_bin, nan_bin, nan_left](std::size_t t) noexcept {
                        const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                        return (b == nan_bin) ? nan_left : (b <= thr_bin);
                    });
            }
        } else if (choice.kind == NodeKind::Categorical) {
            const std::uint8_t* col = bins_base + static_cast<std::size_t>(choice.cat.feature) * n;
            const CatBitset bs = choice.cat.left_bitset;
            advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                               h_seq, leaf_g, leaf_h, leaf_c,
                               [col, rows, is_contiguous, &bs](std::size_t t) noexcept {
                                   return cat_bitset_test(bs, col[is_contiguous ? t : rows[t]]);
                               });
        } else if (choice.kind == NodeKind::Ctr) {
            const std::uint8_t* win_bins = ctr_ctx->state->win_ctr_bins.data();
            const std::uint8_t win_b = ctr_ctx->state->win_ctr_bin_idx;
            if (ws.mvs_pre_gathered) {
                // MITER_EXP_MVS: this level's online CTR side for every row (routing after growth).
                std::uint8_t* bits = ws.mvs_ctr_bits.data();
                const auto bit = static_cast<std::uint8_t>(1U << d);
                for (std::size_t i = 0U; i < n; ++i) {
                    bits[i] |= (win_bins[i] <= win_b) ? std::uint8_t{0} : bit;
                }
            }
            advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                               h_seq, leaf_g, leaf_h, leaf_c,
                               [win_bins, rows, is_contiguous, win_b](std::size_t t) noexcept {
                                   return win_bins[is_contiguous ? t : rows[t]] <= win_b;
                               });
        } else {
            const auto& ob = choice.oblique;
            if (ob.k <= 3U) {
                const std::int16_t* c0 =
                    codes_base + static_cast<std::size_t>(ob.num_indices[0]) * n;
                const std::int16_t* c1 =
                    codes_base + static_cast<std::size_t>(ob.num_indices[1]) * n;
                const std::int16_t* c2 =
                    (ob.k == 3U) ? (codes_base + static_cast<std::size_t>(ob.num_indices[2]) * n)
                                 : c0;
                const std::int32_t w0 = ob.weights[0];
                const std::int32_t w1 = ob.weights[1];
                const std::int32_t w2 = (ob.k == 3U) ? ob.weights[2] : 0;
                const auto thr = static_cast<std::int32_t>(ob.threshold);
                const bool nan_left = ob.nan_go_left;
                advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                                   h_seq, leaf_g, leaf_h, leaf_c,
                                   [c0, c1, c2, rows, is_contiguous, w0, w1, w2, thr,
                                    nan_left](std::size_t t) noexcept {
                                       const std::size_t idx = is_contiguous ? t : rows[t];
                                       const std::int16_t x0 = c0[idx];
                                       const std::int16_t x1 = c1[idx];
                                       const std::int16_t x2 = c2[idx];
                                       if (x0 == kQ16SignedNanCode || x1 == kQ16SignedNanCode ||
                                           x2 == kQ16SignedNanCode) {
                                           return nan_left;
                                       }
                                       return (w0 * x0 + w1 * x1 + w2 * x2) < thr;
                                   });
            } else {
                const std::int64_t thr = ob.threshold;
                const bool nan_left = ob.nan_go_left;
                advance_sym_leaves(
                    choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq, leaf_g,
                    leaf_h, leaf_c,
                    [codes_base, n, rows, is_contiguous, &ob, thr,
                     nan_left](std::size_t t) noexcept {
                        const std::size_t idx = is_contiguous ? t : rows[t];
                        std::int64_t acc = 0;
                        for (std::uint8_t q = 0; q < ob.k; ++q) {
                            const std::int16_t x =
                                codes_base[static_cast<std::size_t>(ob.num_indices[q]) * n + idx];
                            if (x == kQ16SignedNanCode) {
                                return nan_left;
                            }
                            acc += static_cast<std::int64_t>(ob.weights[q]) *
                                   static_cast<std::int64_t>(x);
                        }
                        return acc < thr;
                    });
            }
        }

        const MvsFlags& mf = mvs_flags();
        if (rule.on && (mf.rule_dmax == 0U || d < mf.rule_dmax)) {
            // rule=se: runner-up is the best split among other-feature Axis/Cat, non-winner
            // Oblique, and non-winner Ctr.
            const bool win_ac =
                (choice.kind == NodeKind::Axis || choice.kind == NodeKind::Categorical);
            const bool ru_ac_valid = win_ac ? std::isfinite(rule.g2) : std::isfinite(rule.g1);
            NodeKind ru_kind = NodeKind::Leaf;
            double ru_gain = -std::numeric_limits<double>::infinity();
            AxisSplitCandidate ra;
            CatSplitCandidate rc;
            if (ru_ac_valid) {
                const bool ru_cat = win_ac ? rule.cat2 : rule.cat1;
                ru_kind = ru_cat ? NodeKind::Categorical : NodeKind::Axis;
                ru_gain = win_ac ? rule.g2 : rule.g1;
                ra = win_ac ? rule.a2 : rule.a1;
                rc = win_ac ? rule.c2 : rule.c1;
            }
            if (choice.kind != NodeKind::Oblique && choice.oblique.valid &&
                choice.oblique.gain > ru_gain) {
                ru_kind = NodeKind::Oblique;
                ru_gain = choice.oblique.gain;
            }
            if (choice.kind != NodeKind::Ctr && choice.ctr.valid && choice.ctr.gain > ru_gain) {
                ru_kind = NodeKind::Ctr;
                ru_gain = choice.ctr.gain;
            }
            if (ru_kind != NodeKind::Leaf) {
                if (!mvs_rule_level_ok(ds, ws, n_root, n_leaves, leaf_g, leaf_h, choice, ru_kind,
                                       ra, rc, choice.oblique, choice.ctr, ru_gain, ctr_ctx, lam,
                                       mf.z, mf.tau, n_threads)) {
                    ws.mvs_rule_fail = true;
                    break;
                }
            }
        }
        if (allow_ctr && (choice.kind == NodeKind::Categorical || choice.kind == NodeKind::Ctr)) {
            auto& gain = ctr_ctx->state->cat_split_gain;
            if (choice.kind == NodeKind::Categorical) {
                if (choice.cat.feature < gain.size()) {
                    gain[choice.cat.feature] += choice.gain;
                }
            } else {
                const auto& feats = choice.ctr.proj.cat_features;
                for (const std::uint32_t f : feats) {
                    if (f < gain.size()) {
                        gain[f] += choice.gain / static_cast<double>(feats.size());
                    }
                }
            }
        }
        if (choice.kind == NodeKind::Categorical) {
            add_unique_ctr_proj(used_projs, CtrProjection{{choice.cat.feature}});
        } else if (choice.kind == NodeKind::Ctr) {
            if (!rule.on) {
                choice.ctr_id = ctr_ctx->state->register_ctr(
                    choice.ctr.proj, choice.ctr.kind, ctr_ctx->target_id, choice.ctr.prior_id,
                    choice.ctr.prior_value, *ctr_ctx->model);
            }
            add_unique_ctr_proj(used_projs, choice.ctr.proj);
        }
        level_splits[d] = choice;
        actual_depth = d + 1U;
    }

    if (rule.on && ws.mvs_rule_fail) {
        if (allow_ctr) {
            ctr_ctx->state->cat_split_gain = std::move(saved_cat_gain);
        }
        sym.ctr_prev.clear();
        sym.ctr_prev_tree = static_cast<std::size_t>(-1);
        sym.ctr_prev_depth = static_cast<std::size_t>(-1);
        return Tree{};
    }
    if (rule.on && allow_ctr) {
        for (std::size_t d = 0U; d < actual_depth; ++d) {
            SymSplitChoice& sp = level_splits[d];
            if (sp.kind == NodeKind::Ctr) {
                sp.ctr_id = ctr_ctx->state->register_ctr(sp.ctr.proj, sp.ctr.kind,
                                                         ctr_ctx->target_id, sp.ctr.prior_id,
                                                         sp.ctr.prior_value, *ctr_ctx->model);
            }
        }
    }

    // The tree: one split per level (the oblivious form), or the complete binary tree of depth
    // actual_depth with each level's split copied into its 2^d nodes (the full form).
    const std::size_t n_final_leaves = std::size_t{1} << actual_depth;
    const bool compact = sym.compact_trees;
    Tree tree;
    tree.n_leaves = static_cast<std::uint32_t>(n_final_leaves);
    tree.oblivious = compact;
    tree.nodes.resize(compact ? actual_depth : (2U * n_final_leaves - 1U));

    for (std::size_t d = 0U; d < actual_depth; ++d) {
        const SymSplitChoice& sp = level_splits[d];
        std::uint32_t shared_offset = 0U;
        if (sp.kind == NodeKind::Categorical) {
            shared_offset = static_cast<std::uint32_t>(tree.cat_bitsets.size());
            tree.cat_bitsets.push_back(sp.cat.left_bitset);
        } else if (sp.kind == NodeKind::Oblique && sp.oblique.k > 3U) {
            shared_offset = static_cast<std::uint32_t>(tree.oblique_overflow.size());
            ObliqueOverflow ov;
            ov.features.assign(sp.oblique.features, sp.oblique.features + sp.oblique.k);
            ov.weights.assign(sp.oblique.weights, sp.oblique.weights + sp.oblique.k);
            ov.threshold_i64 = sp.oblique.threshold;
            tree.oblique_overflow.push_back(std::move(ov));
        }

        const std::size_t level_start = compact ? d : (std::size_t{1} << d) - 1U;
        const std::size_t level_cnt = compact ? 1U : std::size_t{1} << d;
        for (std::size_t k = 0U; k < level_cnt; ++k) {
            const std::size_t u = level_start + k;
            Node& nd = tree.nodes[u];
            nd.kind = sp.kind;
            if (!compact) {
                nd.left_child = static_cast<std::uint32_t>(2U * u + 1U);
                nd.right_child = static_cast<std::uint32_t>(2U * u + 2U);
            }
            nd.split_gain = (k == 0U) ? sp.gain : 0.0;
            if (sp.kind == NodeKind::Axis) {
                nd.nan_go_left = sp.axis.nan_go_left;
                nd.feature = sp.axis.feature;
                nd.threshold_u16 = sp.axis.threshold_u16;
            } else if (sp.kind == NodeKind::Categorical) {
                nd.nan_go_left = sp.cat.default_go_left;
                nd.feature = sp.cat.feature;
                nd.cat_bitset_offset = shared_offset;
            } else if (sp.kind == NodeKind::Ctr) {
                nd.feature = sp.ctr_id;
                nd.ctr_threshold = sp.ctr.threshold;
            } else {
                const auto& ob = sp.oblique;
                nd.nan_go_left = ob.nan_go_left;
                nd.oblique_k = ob.k;
                if (ob.k <= 3U) {
                    for (std::uint8_t q = 0; q < ob.k; ++q) {
                        nd.oblique_features[q] = ob.features[q];
                        nd.oblique_weights[q] = ob.weights[q];
                    }
                    nd.threshold_i32 = static_cast<std::int32_t>(ob.threshold);
                } else {
                    nd.overflow_offset = shared_offset;
                }
            }
        }
    }

    // MITER_EXP_MVS rule=eff compares the sample's leaf steps with all rows' ones: it reads the
    // exact (weighted) leaf sums, also under MITER_EXP_QHIST with renew=0.
    const bool mvs_eff = ws.mvs_pre_gathered && mvs_flags().rule_eff;
    const bool q_exact = sym.qcfg.bits > 0 && n_root > 0U && (sym.qcfg.renew || mvs_eff);
    double q_leaf_g[kSymMaxLeaves] = {};
    double q_leaf_h[kSymMaxLeaves] = {};
    if (q_exact) {
        // Leaf values from the exact gradients (the split search saw the quantized ones): per
        // chunk sums reduced in chunk order, as advance_sym_leaves does.
        const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
        const std::size_t L = n_final_leaves;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)                                                      \
    num_threads(n_threads) if (n_threads > 1 && n_chunks > 1U && n_root >= 32768U)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            double* cg = sym.chunk_leaf_g.data() + cu * L;
            double* ch = sym.chunk_leaf_h.data() + cu * L;
            std::fill(cg, cg + L, 0.0);
            std::fill(ch, ch + L, 0.0);
            for (std::size_t t = r0; t < r1; ++t) {
                cg[leaf_ids[t]] += static_cast<double>(g_exact[t]);
                ch[leaf_ids[t]] += static_cast<double>(h_exact[t]);
            }
        }
        for (std::size_t c = 0; c < n_chunks; ++c) {
            for (std::size_t l = 0; l < L; ++l) {
                q_leaf_g[l] += sym.chunk_leaf_g[c * L + l];
                q_leaf_h[l] += sym.chunk_leaf_h[c * L + l];
            }
        }
        if (sym.qcfg.renew) {
            std::copy(q_leaf_g, q_leaf_g + L, leaf_g);
            std::copy(q_leaf_h, q_leaf_h + L, leaf_h);
        }
    }
    if (mvs_eff) {
        for (std::size_t l = 0U; l < n_final_leaves; ++l) {
            ws.mvs_samp_g[l] = q_exact ? q_leaf_g[l] : leaf_g[l];
            ws.mvs_samp_h[l] = q_exact ? q_leaf_h[l] : leaf_h[l];
        }
    }

    double leaf_vals[kSymMaxLeaves] = {};
    const double lr = params.learning_rate;
    for (std::size_t l = 0; l < n_final_leaves; ++l) {
        const double denom = leaf_h[l] + lam;
        const double val = (leaf_c[l] > 0 && denom > 0.0) ? (lr * (-leaf_g[l] / denom)) : 0.0;
        leaf_vals[l] = val;
        if (!compact) {
            Node& ln = tree.nodes[(n_final_leaves - 1U) + l];
            ln.kind = NodeKind::Leaf;
            ln.leaf_value = val;
        }
    }
    if (compact) {
        tree.leaf_values.assign(leaf_vals, leaf_vals + n_final_leaves);
    }

    if (train_scores != nullptr) {
        if (!bagging) {
            if (n_threads > 1 && n_root >= 32768U) {
                const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                    const std::size_t t0 = static_cast<std::size_t>(c) * kDetChunkRows;
                    const std::size_t t1 = std::min(t0 + kDetChunkRows, n_root);
                    for (std::size_t t = t0; t < t1; ++t) {
                        train_scores[t] += leaf_vals[leaf_ids[t]];
                    }
                }
            } else {
                for (std::size_t t = 0; t < n_root; ++t) {
                    train_scores[t] += leaf_vals[leaf_ids[t]];
                }
            }
        } else {
            for (std::size_t t = 0; t < n_root; ++t) {
                train_scores[rows[t]] += leaf_vals[leaf_ids[t]];
            }
            if (!ws.oob_rows.empty()) {
                if (allow_ctr) {
                    finalize_pending_ctr_tables(ds, *ctr_ctx->state, ctr_ctx->target_y,
                                                ctr_ctx->prior, ctr_ctx->sample_weight,
                                                params.ctr_prior_weight, ctr_ctx->target_id,
                                                *ctr_ctx->model, ctr_ctx->state->scratch);
                }
                Evaluator::add_tree_predictions_from_codes(
                    tree, codes_base, n, p_num, ws.feature_to_num_idx, train_scores, bins_base,
                    params.n_jobs, ws.oob_rows.data(), ws.oob_rows.size(),
                    allow_ctr ? ctr_ctx->model : nullptr,
                    allow_ctr ? ds.cat_hashes_col_major().data() : nullptr,
                    allow_ctr ? &ws.feature_to_cat_idx : nullptr);
            }
        }
    }

    return tree;
}

} // namespace miter
