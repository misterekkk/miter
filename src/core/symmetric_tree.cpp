#include "core/symmetric_tree.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/categorical.hpp"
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

// honest_min_depth: row r of tree t is in half B (a hash of seed, tree and original row index).
// The same hash as the stage-4 switch MITER_EXP_E27 (exp/small-binary), so that H3 reproduces.
inline bool honest_in_b(std::uint64_t seed, std::uint64_t tree, std::uint64_t row) noexcept {
    std::uint64_t z = (seed * 0x9E3779B97F4A7C15ULL) ^
                      ((tree + 0xE27E27ULL) * 0xBF58476D1CE4E5B9ULL) ^
                      (row * 0x94D049BB133111EBULL);
    z ^= z >> 30U;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27U;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return (z & 1U) != 0U;
}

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

// MITER_EXP_QHIST: "bits=B[,renew=0|1][,int=0|1]" or just "B" (2 <= B <= 15). Unset / "0" = off.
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

// MITER_EXP_OSRQ: "eps=E[,floor=N][,probe=0|1][,log=PATH]" or just "E". Unset / "0" = off.
// eps > 0: each level's oblique sample size is n_s* = 8 ln(m) phi n / (eps^2 G_ref): the size at
// which the expected regret of picking the best of m directions on the sample, bounded by
// sqrt(2 ln m) times the sampled gain's noise sd 2 sqrt(phi G n / n_s), is at most eps of the
// level's best axis / categorical gain G_ref (phi = residual variance per unit hessian, from the
// level's rows). The stride is the largest power of two with n / stride >= max(n_s*, floor);
// stride < 2 = exact search. It replaces oblique_sample_rows. eps = 0 with log / probe set is a
// diagnostic run with the model unchanged.
SymmetricWorkspace::OsrqConfig osrq_config_from_env() {
    SymmetricWorkspace::OsrqConfig cfg;
    const char* v = std::getenv("MITER_EXP_OSRQ"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return cfg;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        const std::size_t eq = tok.find('=');
        const std::string key = (eq == std::string::npos) ? "eps" : tok.substr(0U, eq);
        const std::string val = (eq == std::string::npos) ? tok : tok.substr(eq + 1U);
        if (!tok.empty()) {
            if (key == "eps") {
                cfg.eps = std::strtod(val.c_str(), nullptr);
            } else if (key == "floor") {
                cfg.floor = static_cast<std::size_t>(std::strtoull(val.c_str(), nullptr, 10));
            } else if (key == "probe") {
                cfg.probe = std::strtol(val.c_str(), nullptr, 10) != 0;
            } else if (key == "topk") {
                cfg.topk = std::strtol(val.c_str(), nullptr, 10) != 0;
            } else if (key == "log") {
                cfg.log = val;
            } else {
                throw std::invalid_argument("MITER_EXP_OSRQ: unknown key " + key);
            }
        }
        pos = end + 1U;
    }
    if (!(cfg.eps >= 0.0) || cfg.floor < 2U) {
        throw std::invalid_argument("MITER_EXP_OSRQ: eps must be >= 0 and floor >= 2");
    }
    return cfg;
}

// Thread CPU time in ns (diagnostic log only); steady wall time where there is no thread clock.
inline double osrq_thread_cpu_ns() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
#else
    return std::chrono::duration<double, std::nano>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
#endif
}

// Residual variance per unit hessian of the level: sum_i (g_i - h_i G_l / H_l)^2 / sum_i h_i over
// the rows of every leaf l (the noise model Var(g_i) = h_i phi). One sequential pass.
double osrq_level_phi(const float* g, const float* h, const std::uint8_t* leaf_ids, std::size_t n,
                      std::size_t n_leaves, const double* leaf_g, const double* leaf_h) noexcept {
    double sgg[kSymMaxLeaves] = {};
    double sgh[kSymMaxLeaves] = {};
    double shh[kSymMaxLeaves] = {};
    for (std::size_t t = 0; t < n; ++t) {
        const double gv = g[t];
        const double hv = h[t];
        const std::uint8_t l = leaf_ids[t];
        sgg[l] += gv * gv;
        sgh[l] += gv * hv;
        shh[l] += hv * hv;
    }
    double num = 0.0;
    double den = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_h[l] > 0.0) {
            const double r = leaf_g[l] / leaf_h[l];
            num += sgg[l] - 2.0 * r * sgh[l] + r * r * shh[l];
            den += leaf_h[l];
        }
    }
    return (den > 0.0 && num > 0.0) ? num / den : 0.0;
}

// Appends this tree's diagnostic lines to the MITER_EXP_OSRQ log at the end of the tree.
struct OsrqTreeLog {
    const SymmetricWorkspace::OsrqConfig& cfg;
    std::string buf;
    double t0 = 0.0;
    std::size_t tree_index = 0;
    std::size_t n_root = 0;
    const std::size_t* depth = nullptr;
    explicit OsrqTreeLog(const SymmetricWorkspace::OsrqConfig& c) : cfg(c) {}
    OsrqTreeLog(const OsrqTreeLog&) = delete;
    OsrqTreeLog& operator=(const OsrqTreeLog&) = delete;
    OsrqTreeLog(OsrqTreeLog&&) = delete;
    OsrqTreeLog& operator=(OsrqTreeLog&&) = delete;
    ~OsrqTreeLog() {
        if (cfg.log.empty()) {
            return;
        }
        try {
            char line[160];
            std::snprintf(line, sizeof(line), "T %zu %zu %zu %.0f\n", tree_index, n_root,
                          (depth != nullptr) ? *depth : 0U, osrq_thread_cpu_ns() - t0);
            buf += line;
            std::ofstream f(cfg.log, std::ios::app);
            f << buf;
        } catch (...) {
            buf.clear(); // a diagnostic log never stops a fit: the lines are dropped
        }
    }
};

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

// Quantizes this tree's gradients (MITER_EXP_QHIST): integer levels with unbiased stochastic
// rounding keyed by (random_state, tree, row), so the result is independent of the thread count,
// and their dequantized float values (exact: small integer times a power of two).
void qhist_quantize(SymmetricWorkspace& sym, const float* g_seq, const float* h_seq,
                    const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                    const Params& params, std::size_t tree_index, int n_threads) {
    const int bits = sym.qcfg.bits;
    const double qg_max = std::ldexp(1.0, bits - 1) - 1.0;
    const double qh_max = std::ldexp(1.0, bits) - 1.0;
    double gmax = 0.0;
    double hmax = 0.0;
    bool unit = true;
    for (std::size_t t = 0U; t < n_root; ++t) {
        gmax = std::max(gmax, std::fabs(static_cast<double>(g_seq[t])));
        hmax = std::max(hmax, static_cast<double>(h_seq[t]));
        unit = unit && (h_seq[t] == 1.0F);
    }
    const double gs = qhist_step(gmax, qg_max);
    const double hs = qhist_step(hmax, qh_max);
    sym.q_gs = gs;
    sym.q_hs = hs;
    // Packed word: count in [0, cb) bits, hessian levels in [cb, cb + hb), gradient levels (signed)
    // in [cb + hb, 64). Each field holds the sum over all n_root rows, so no field ever carries
    // into the next; with unit hessians the hessian field is left out (it equals the count).
    const auto width = [](double v) {
        unsigned b = 0U;
        while (b < 64U && std::ldexp(1.0, static_cast<int>(b)) <= v) {
            ++b;
        }
        return b; // smallest b with v < 2^b
    };
    const double nr = static_cast<double>(n_root);
    const unsigned cb = width(nr);
    const unsigned hb = unit ? 0U : width(nr * qh_max);
    const unsigned gb = width(nr * qg_max) + 1U;
    sym.q_hshift = cb;
    sym.q_gshift = cb + hb;
    sym.q_int = sym.qcfg.int_kernels && (cb + hb + gb <= 64U);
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
    const bool q_int = sym.q_int;
    const unsigned hsh = sym.q_hshift;
    const unsigned gsh = sym.q_gshift;
    const double inv_gs = 1.0 / gs;
    const double inv_hs = 1.0 / hs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                          \
    num_threads(n_threads) if (n_threads > 1 && n_root >= 32768U)
#endif
    for (std::ptrdiff_t ts = 0; ts < static_cast<std::ptrdiff_t>(n_root); ++ts) {
        const auto t = static_cast<std::size_t>(ts);
        const std::uint64_t r = is_contiguous ? t : rows[t];
        const double u = qhist_uniform(key, 2U * r);
        const double v = qhist_uniform(key, 2U * r + 1U);
        // inv_gs is a power of two, so g * inv_gs is exact; floor(x + u) rounds x up with
        // probability frac(x): E[q] = x.
        const double xg = static_cast<double>(g_seq[t]) * inv_gs;
        const double xh = static_cast<double>(h_seq[t]) * inv_hs;
        const double fg = std::min(std::max(std::floor(xg + u), -qg_max), qg_max);
        const double fh = std::min(std::max(std::floor(xh + v), 0.0), qh_max);
        const auto ig = static_cast<std::int64_t>(fg);
        const auto ih = static_cast<std::uint64_t>(fh);
        if (q_int) {
            qw[t] = (static_cast<std::uint64_t>(ig) << gsh) + (unit ? 0U : (ih << hsh)) + 1U;
        }
        qg[t] = static_cast<float>(fg * gs);
        qh[t] = static_cast<float>(fh * hs);
    }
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
    osrq = osrq_config_from_env();
    osrq_codes.clear();
    osr_topk_f = 0.0;
    osr_topk_k = 0U;
    if (const char* tk = std::getenv("MITER_EXP_OSR_TOPK"); // NOLINT(concurrency-mt-unsafe)
        tk != nullptr && *tk != '\0') {
        const std::string tks(tk);
        if (tks.rfind("k=", 0) == 0) {
            osr_topk_k = static_cast<std::size_t>(std::strtoull(tks.c_str() + 2, nullptr, 10));
        } else {
            osr_topk_f = std::strtod(tks.c_str(), nullptr);
        }
        if (osr_topk_k == 0U && !(osr_topk_f > 0.0)) {
            throw std::invalid_argument("MITER_EXP_OSR_TOPK: F > 0 or k=N (N >= 1)");
        }
    }
    q_int = false;
    if (qcfg.bits > 0) {
        q_axis.resize(axis_multi_hists.size());
        q_prev.resize(prev_axis_hists.size());
        q_obl.resize(multi_hists.size());
        q_obl1.resize(oblique_thread_hists.size());
        small_qw.resize(small_g.size());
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
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::uint32_t r = rows[t];
            ws.g_ordered[t] = g[r];
            ws.h_ordered[t] = h[r];
        }
        g_seq = ws.g_ordered.data();
        h_seq = ws.h_ordered.data();
    }
    const float* g_exact = g_seq;
    const float* h_exact = h_seq;
    // honest_min_depth: the split search sees only half A (B rows' g and h zeroed); g_exact and
    // h_exact keep every row for the honest gain and the leaf values. MITER_EXP_QHIST does not
    // quantize honest trees.
    const bool honest = ws.honest_min_depth >= 0;
    const auto honest_from = static_cast<std::size_t>(honest ? ws.honest_min_depth : 0);
    const std::uint8_t* in_b = nullptr;
    if (honest) {
        sym.honest_g.resize(n_root);
        sym.honest_h.resize(n_root);
        sym.honest_b.resize(n_root);
        const auto seed = static_cast<std::uint64_t>(params.random_state);
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::uint64_t r = bagging ? rows[t] : t;
            const bool b = honest_in_b(seed, tree_index, r);
            sym.honest_b[t] = b ? 1U : 0U;
            sym.honest_g[t] = b ? 0.0F : g_seq[t];
            sym.honest_h[t] = b ? 0.0F : h_seq[t];
        }
        g_seq = sym.honest_g.data();
        h_seq = sym.honest_h.data();
        in_b = sym.honest_b.data();
    }
    sym.q_int = false;
    if (sym.qcfg.bits > 0 && n_root > 0U && !honest) {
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
    // honest_min_depth: per leaf, G on B and H on all rows (the terms of the honest gain
    // sum_l G_A G_B / (H + lambda), children minus parents).
    double honest_gb[kSymMaxLeaves] = {};
    double honest_hf[kSymMaxLeaves] = {};
    auto honest_leaf_stats = [&](std::size_t n_lv) {
        std::fill(honest_gb, honest_gb + n_lv, 0.0);
        std::fill(honest_hf, honest_hf + n_lv, 0.0);
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::uint8_t l = leaf_ids[t];
            if (in_b[t] != 0U) {
                honest_gb[l] += static_cast<double>(g_exact[t]);
            }
            honest_hf[l] += static_cast<double>(h_exact[t]);
        }
    };
    auto honest_score = [&](std::size_t n_lv, const double* ga, const std::int32_t* c) {
        double sc = 0.0;
        for (std::size_t l = 0; l < n_lv; ++l) {
            if (c[l] > 0 && honest_hf[l] + params.lambda_l2 > 0.0) {
                sc += ga[l] * honest_gb[l] / (honest_hf[l] + params.lambda_l2);
            }
        }
        return sc;
    };
    if (honest) {
        honest_leaf_stats(1U);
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
    OsrqTreeLog osrq_log{sym.osrq};
    if (!sym.osrq.log.empty()) {
        osrq_log.t0 = osrq_thread_cpu_ns();
        osrq_log.tree_index = tree_index;
        osrq_log.n_root = n_root;
        osrq_log.depth = &actual_depth;
    }
    const double lam = params.lambda_l2;
    const double min_h = params.min_sum_hessian_in_leaf;
    const std::int32_t min_c = params.min_data_in_leaf;
    const double min_gain = params.min_gain_to_split;
    const int n_threads =
        std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));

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
        std::string osrq_line; // MITER_EXP_OSRQ log: this level's line (diagnostic only)
        std::string osrq_cand; // topk probe: per-candidate lines after it
        const bool allow_oblique =
            (params.m_mult > 0) &&
            (params.oblique_max_depth < 0 || static_cast<int>(d) <= params.oblique_max_depth) &&
            (ws.oblique.cur_m > 0U);
        if (allow_oblique) {
            // MITER_EXP_OSRQ: the stride from the gain noise (0 = exact search); off = the fixed T.
            const bool osrq_on = sym.osrq.eps > 0.0;
            const bool osrq_diag = !sym.osrq.log.empty();
            const double g_ref = choice.valid ? choice.gain : 0.0;
            double osrq_phi = 0.0;
            double osrq_ns = 0.0;
            std::size_t osrq_stride = 0U;
            if (osrq_on || sym.osrq.probe) { // a log alone only times the search
                osrq_phi = osrq_level_phi(g_seq, h_seq, leaf_ids, n_root, n_leaves, leaf_g, leaf_h);
                const auto m_cand = static_cast<double>(ws.oblique.cur_m);
                const double eps = osrq_on ? sym.osrq.eps : 1.0;
                osrq_ns = (g_ref > 0.0 && m_cand >= 2.0)
                              ? 8.0 * std::log(m_cand) * osrq_phi * static_cast<double>(n_root) /
                                    (eps * eps * g_ref)
                              : static_cast<double>(n_root);
                if (osrq_on) {
                    const double target = std::max(osrq_ns, static_cast<double>(sym.osrq.floor));
                    std::size_t st = 1U;
                    while (static_cast<double>(n_root) / static_cast<double>(2U * st) >= target) {
                        st *= 2U;
                    }
                    osrq_stride = (st >= 2U) ? st : 0U;
                }
            }
            const bool sampled =
                osrq_on ? (osrq_stride >= 2U)
                        : (params.oblique_sample_rows > 0 &&
                           n_root > static_cast<std::size_t>(params.oblique_sample_rows));
            const double osrq_t0 = osrq_diag ? osrq_thread_cpu_ns() : 0.0;
            choice.oblique =
                sampled
                    ? find_sym_oblique_split_sampled(ds, rows, n_root, is_contiguous, leaf_ids,
                                                     n_leaves, g_seq, h_seq, leaf_g, leaf_h, leaf_c,
                                                     parent_score, tree_index, static_cast<int>(d),
                                                     params, ws.oblique, sym, osrq_stride)
                    : find_sym_oblique_split(ds, rows, n_root, is_contiguous, leaf_ids, n_leaves,
                                             g_seq, h_seq, leaf_g, leaf_h, leaf_c, parent_score,
                                             tree_index, static_cast<int>(d), params, ws.oblique,
                                             sym);
            if (osrq_diag) {
                const double t_obl = osrq_thread_cpu_ns() - osrq_t0;
                const std::size_t used_stride =
                    !sampled ? 1U
                    : osrq_on
                        ? osrq_stride
                        : (n_root + static_cast<std::size_t>(params.oblique_sample_rows) - 1U) /
                              static_cast<std::size_t>(params.oblique_sample_rows);
                char line[512];
                int len = std::snprintf(
                    line, sizeof(line), "L %zu %zu %zu %zu %zu %.9g %.9g %.6g %.9g %zu %.0f",
                    tree_index, d, n_root, n_leaves, ws.oblique.cur_m, g_ref, osrq_phi, osrq_ns,
                    choice.oblique.valid ? choice.oblique.gain : -1.0, used_stride, t_obl);
                std::string extra;
                if (sym.osrq.probe && !sampled) {
                    // The exact gain of the direction each sampled search would pick (no effect on
                    // the model: the exact choice is kept).
                    const ObliqueSplitCandidate keep = choice.oblique;
                    for (std::size_t st = 2U; st <= 32U; st *= 2U) {
                        if (n_root / st < 1024U) {
                            break;
                        }
                        const ObliqueSplitCandidate pr = find_sym_oblique_split_sampled(
                            ds, rows, n_root, is_contiguous, leaf_ids, n_leaves, g_seq, h_seq,
                            leaf_g, leaf_h, leaf_c, parent_score, tree_index, static_cast<int>(d),
                            params, ws.oblique, sym, st);
                        char pb[48];
                        std::snprintf(pb, sizeof(pb), " %zu:%.9g", st, pr.valid ? pr.gain : -1.0);
                        extra += pb;
                    }
                    if (sym.osrq.topk) {
                        // Per candidate j: exact gain on all rows, then per stride s the gain on
                        // the sample and on its even / odd halves (sample scale; no refit).
                        for (std::size_t j = 0; j < ws.oblique.cur_m; ++j) {
                            ws.oblique.probe_only = static_cast<std::int64_t>(j);
                            const ObliqueSplitCandidate ex = find_sym_oblique_split(
                                ds, rows, n_root, is_contiguous, leaf_ids, n_leaves, g_seq, h_seq,
                                leaf_g, leaf_h, leaf_c, parent_score, tree_index,
                                static_cast<int>(d), params, ws.oblique, sym);
                            char cb[96];
                            std::snprintf(cb, sizeof(cb), "C %zu %zu %zu %.9g", tree_index, d, j,
                                          ex.valid ? ex.gain : -1.0);
                            osrq_cand += cb;
                            sym.probe_no_refit = true;
                            for (const std::size_t st : {2U, 3U, 4U, 6U, 8U}) {
                                if (n_root / st < 2048U) {
                                    break;
                                }
                                double gs[3] = {-1.0, -1.0, -1.0};
                                for (int hf = 0; hf < 3; ++hf) {
                                    sym.probe_half = hf;
                                    const ObliqueSplitCandidate pr = find_sym_oblique_split_sampled(
                                        ds, rows, n_root, is_contiguous, leaf_ids, n_leaves, g_seq,
                                        h_seq, leaf_g, leaf_h, leaf_c, parent_score, tree_index,
                                        static_cast<int>(d), params, ws.oblique, sym, st);
                                    gs[hf] = pr.valid ? pr.gain : -1.0;
                                }
                                std::snprintf(cb, sizeof(cb), " %zu:%.9g:%.9g:%.9g", st, gs[0],
                                              gs[1], gs[2]);
                                osrq_cand += cb;
                            }
                            osrq_cand += '\n';
                            sym.probe_half = 0;
                            sym.probe_no_refit = false;
                        }
                        ws.oblique.probe_only = -1;
                    }
                    choice.oblique = keep;
                }
                if (len > 0) {
                    osrq_line.assign(line);
                    osrq_line += extra;
                }
            }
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

        if (!osrq_line.empty()) {
            char tail[64];
            std::snprintf(tail, sizeof(tail), " | %d %.9g\n",
                          choice.valid ? static_cast<int>(choice.kind) : -1,
                          choice.valid ? choice.gain : -1.0);
            osrq_log.buf += osrq_line;
            osrq_log.buf += tail;
            osrq_log.buf += osrq_cand;
        }
        if (!choice.valid) {
            break;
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
            choice.ctr_id = ctr_ctx->state->register_ctr(choice.ctr.proj, choice.ctr.kind,
                                                         ctr_ctx->target_id, choice.ctr.prior_id,
                                                         choice.ctr.prior_value, *ctr_ctx->model);
            add_unique_ctr_proj(used_projs, choice.ctr.proj);
        }
        level_splits[d] = choice;
        actual_depth = d + 1U;
        double honest_parent = 0.0;
        double honest_pg[kSymMaxLeaves / 2U] = {};
        double honest_ph[kSymMaxLeaves / 2U] = {};
        std::int32_t honest_pc[kSymMaxLeaves / 2U] = {};
        if (honest) {
            honest_parent = honest_score(n_leaves, leaf_g, leaf_c);
            std::copy(leaf_g, leaf_g + n_leaves, honest_pg);
            std::copy(leaf_h, leaf_h + n_leaves, honest_ph);
            std::copy(leaf_c, leaf_c + n_leaves, honest_pc);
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
        if (honest) {
            honest_leaf_stats(next_leaves);
            if (d >= honest_from &&
                honest_score(next_leaves, leaf_g, leaf_c) - honest_parent <= 0.0) {
                // Not kept: undo the level (leaf id = parent << 1 | side). As in the stage-4
                // switch, what choosing it recorded (a registered CTR, the categorical gain
                // tally) stays.
                for (std::size_t t = 0; t < n_root; ++t) {
                    leaf_ids[t] = static_cast<std::uint8_t>(leaf_ids[t] >> 1U);
                }
                std::copy(honest_pg, honest_pg + n_leaves, leaf_g);
                std::copy(honest_ph, honest_ph + n_leaves, leaf_h);
                std::copy(honest_pc, honest_pc + n_leaves, leaf_c);
                actual_depth = d;
                break;
            }
        }
    }

    // honest_min_depth: leaf values on all rows.
    if (honest) {
        const std::size_t n_lv = std::size_t{1} << actual_depth;
        std::fill(leaf_g, leaf_g + n_lv, 0.0);
        std::fill(leaf_h, leaf_h + n_lv, 0.0);
        std::fill(leaf_c, leaf_c + n_lv, 0);
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::uint8_t l = leaf_ids[t];
            leaf_g[l] += static_cast<double>(g_exact[t]);
            leaf_h[l] += static_cast<double>(h_exact[t]);
            leaf_c[l] += 1;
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

    if (sym.qcfg.bits > 0 && sym.qcfg.renew && n_root > 0U && !honest) {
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
        std::fill(leaf_g, leaf_g + L, 0.0);
        std::fill(leaf_h, leaf_h + L, 0.0);
        for (std::size_t c = 0; c < n_chunks; ++c) {
            for (std::size_t l = 0; l < L; ++l) {
                leaf_g[l] += sym.chunk_leaf_g[c * L + l];
                leaf_h[l] += sym.chunk_leaf_h[c * L + l];
            }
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
