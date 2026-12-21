#include "core/symmetric_tree.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/det_math.hpp"
#include "core/exp_v41.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/categorical.hpp"
#include "core/exp_cat.hpp"
#include "core/exp_deff.hpp"
#include "core/exp_fable.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_keyed.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_mc.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_paircat.hpp"
#include "core/exp_prof.hpp"
#include "core/exp_sb.hpp"
#include "core/exp_stat_hp.hpp"
#include "core/rng.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "model/oblique_route.hpp"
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
void advance_sym_leaves(const SymSplitChoice& /*unused*/, LeafId* leaf_ids, std::size_t n_root,
                        std::size_t new_n_leaves, int n_jobs, SymmetricWorkspace& sym,
                        const float* g_seq, const float* h_seq, double* leaf_g, double* leaf_h,
                        std::int32_t* leaf_c, Pred pred) noexcept {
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
                const LeafId new_l = static_cast<LeafId>((leaf_ids[t] << 1U) | (pred(t) ? 0U : 1U));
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
                const LeafId new_l = static_cast<LeafId>((leaf_ids[t] << 1U) | (pred(t) ? 0U : 1U));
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

// MITER_EXP_UGAIN: unset / "0" = off, "1" = debiased gain + stop at <= 0, "2" = also the LCB stop
// (gain - z * SE <= 0 stops the level), "pq" = as 1 with the pooled-noise Q (core/exp_noise.hpp).
// MITER_EXP_UGAIN_Z: z for mode 2 (default 1, > 0).
SymmetricWorkspace::UGainConfig ugain_config_from_env() {
    SymmetricWorkspace::UGainConfig cfg;
    const char* v = std::getenv("MITER_EXP_UGAIN"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return cfg;
    }
    const std::string s(v);
    if (s == "0") {
        return cfg;
    }
    if (s == "1") {
        cfg.mode = 1;
    } else if (s == "2") {
        cfg.mode = 2;
    } else if (s == "pq") {
        cfg.mode = 3;
    } else {
        throw std::invalid_argument("MITER_EXP_UGAIN: expected 0, 1, 2 or pq, got " + s);
    }
    const char* zv = std::getenv("MITER_EXP_UGAIN_Z"); // NOLINT(concurrency-mt-unsafe)
    if (zv != nullptr && *zv != '\0') {
        char* end = nullptr;
        const double z = std::strtod(zv, &end);
        if (end == zv || *end != '\0' || !std::isfinite(z) || !(z > 0.0)) {
            throw std::invalid_argument("MITER_EXP_UGAIN_Z: expected a finite number > 0");
        }
        cfg.z = z;
    }
    const char* nv = std::getenv("MITER_EXP_UGAIN_NOSUB"); // NOLINT(concurrency-mt-unsafe)
    if (nv != nullptr && *nv != '\0') {
        const std::string ns(nv);
        if (ns == "1") {
            cfg.nosub = true;
        } else if (ns != "0") {
            throw std::invalid_argument("MITER_EXP_UGAIN_NOSUB: expected 0 or 1, got " + ns);
        }
    }
    return cfg;
}

// MITER_EXP_LOO_F: unset / "0" = off, "1" = leave-one-out training-score update.
bool loo_f_from_env() {
    const char* v = std::getenv("MITER_EXP_LOO_F"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return false;
    }
    if (std::string(v) == "1") {
        return true;
    }
    throw std::invalid_argument("MITER_EXP_LOO_F: expected 0 or 1, got " + std::string(v));
}

// MITER_EXP_A2: unset / "0" = off, "1" = hard leaf shrink (1 - Q / G^2)_+, "soft" = G^2 / (G^2 +
// Q).
int a2_from_env() {
    const char* v = std::getenv("MITER_EXP_A2"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return 0;
    }
    const std::string s(v);
    if (s == "0") {
        return 0;
    }
    if (s == "1") {
        return 1;
    }
    if (s == "soft") {
        return 2;
    }
    throw std::invalid_argument("MITER_EXP_A2: expected 0, 1 or soft, got " + s);
}

// MITER_EXP_MAXT: "kappa=K[,floor=F][,reps=R][,h3=stack|replace]" or just "K". Unset / "0" = off.
// MITER_EXP_PSEL: "1" = on. Both are read once per fit (SymmetricWorkspace::prepare).
SymmetricWorkspace::MaxtConfig maxt_config_from_env() {
    SymmetricWorkspace::MaxtConfig cfg;
    const char* ps = std::getenv("MITER_EXP_PSEL"); // NOLINT(concurrency-mt-unsafe)
    if (ps != nullptr && *ps != '\0' && std::string(ps) != "0") {
        if (std::string(ps) != "1") {
            throw std::invalid_argument("MITER_EXP_PSEL: expected 0 or 1");
        }
        cfg.psel = true;
    }
    const char* v = std::getenv("MITER_EXP_MAXT"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return cfg;
    }
    cfg.on = true;
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        const std::size_t eq = tok.find('=');
        const std::string key = (eq == std::string::npos) ? "kappa" : tok.substr(0U, eq);
        const std::string val = (eq == std::string::npos) ? tok : tok.substr(eq + 1U);
        if (!tok.empty()) {
            char* stop = nullptr;
            if (key == "kappa") {
                cfg.kappa = std::strtod(val.c_str(), &stop);
            } else if (key == "floor") {
                cfg.floor = static_cast<int>(std::strtol(val.c_str(), &stop, 10));
            } else if (key == "reps") {
                cfg.reps = static_cast<int>(std::strtol(val.c_str(), &stop, 10));
            } else if (key == "h3") {
                if (val != "stack" && val != "replace") {
                    throw std::invalid_argument("MITER_EXP_MAXT: h3 must be stack or replace");
                }
                cfg.replace_h3 = (val == "replace");
            } else if (key == "recal") {
                if (val != "0" && val != "1") {
                    throw std::invalid_argument("MITER_EXP_MAXT: recal must be 0 or 1");
                }
                cfg.recal = (val == "1");
            } else {
                throw std::invalid_argument("MITER_EXP_MAXT: unknown key " + key);
            }
            if (stop != nullptr && (stop == val.c_str() || *stop != '\0')) {
                throw std::invalid_argument("MITER_EXP_MAXT: bad value for " + key);
            }
        }
        pos = end + 1U;
    }
    if (!(cfg.kappa >= 0.0) || !std::isfinite(cfg.kappa) || cfg.floor < 0 || cfg.floor > 8 ||
        cfg.reps < 1 || cfg.reps > 256) {
        throw std::invalid_argument(
            "MITER_EXP_MAXT: need kappa >= 0, floor in [0, 8], reps in [1, 256]");
    }
    return cfg;
}

// MITER_EXP_A1: "1" (nu from the level, as PSEL), "q" (nu from MITER_EXP_UGAIN's Q channel) or
// "sf" (A1-SF: nu from the level, p-values recalibrated per family class on SFLIP shadows).
// MITER_EXP_B2: "1", "pen" or "sf". Unset / "0" = off. MITER_EXP_B2_LOG: diagnostic path.
// "sf" (B2-SF) prunes after growth with MITER_EXP_MAXT's shadow-calibrated level bar: the level
// score is gain - kappa * tau_d * nu_d (what MAXT's stop tests), MAXT does not stop during growth,
// and levels below MAXT's floor are always kept. Needs MITER_EXP_MAXT.
SymmetricWorkspace::U2Config u2_config_from_env(int ugain_mode, bool psel, bool maxt_on) {
    SymmetricWorkspace::U2Config cfg;
    const char* a = std::getenv("MITER_EXP_A1"); // NOLINT(concurrency-mt-unsafe)
    if (a != nullptr && *a != '\0' && std::string(a) != "0") {
        const std::string s(a);
        if (s == "1") {
            cfg.a1 = 1;
        } else if (s == "q") {
            if (ugain_mode == 0) {
                throw std::invalid_argument("MITER_EXP_A1=q needs MITER_EXP_UGAIN (the Q channel)");
            }
            cfg.a1 = 2;
        } else if (s == "sf") {
            cfg.a1 = 3;
        } else {
            throw std::invalid_argument("MITER_EXP_A1: expected 0, 1, q or sf, got " + s);
        }
    }
    const char* b = std::getenv("MITER_EXP_B2"); // NOLINT(concurrency-mt-unsafe)
    if (b != nullptr && *b != '\0' && std::string(b) != "0") {
        const std::string s(b);
        if (s == "1") {
            cfg.b2 = 1;
        } else if (s == "pen") {
            cfg.b2 = 2;
        } else if (s == "sf") {
            cfg.b2 = 3;
        } else {
            throw std::invalid_argument("MITER_EXP_B2: expected 0, 1, pen or sf, got " + s);
        }
        if (cfg.b2 == 3 && !maxt_on) {
            throw std::invalid_argument("MITER_EXP_B2=sf needs MITER_EXP_MAXT (the shadow bar)");
        }
        if (cfg.b2 == 2 && cfg.a1 == 0 && !psel) {
            throw std::invalid_argument("MITER_EXP_B2=pen needs MITER_EXP_PSEL or MITER_EXP_A1");
        }
        const char* lg = std::getenv("MITER_EXP_B2_LOG"); // NOLINT(concurrency-mt-unsafe)
        if (lg != nullptr) {
            cfg.b2_log = lg;
        }
    }
    return cfg;
}

// SFLIP: row `row` of shadow `rep` has its gradient negated. A hash of (seed, rep, original row
// index) only: no draw of the fit's own streams is consumed, and a row gets the same sign in
// every class's gradient (multiclass: the row, not the class, is the resampling unit).
inline bool sflip_negative(std::uint64_t seed, std::uint64_t rep, std::uint64_t row) noexcept {
    std::uint64_t z = (seed * 0xD1B54A32D192ED03ULL) ^
                      ((rep + 0x5F11BULL) * 0xBF58476D1CE4E5B9ULL) ^ (row * 0x94D049BB133111EBULL);
    z ^= z >> 30U;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27U;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return (z & 1U) != 0U;
}

// PSEL penalty tables, in units of the level's null scale nu_d, by level width L = 2^d (rows:
// L = 1, 2, 4, 8, 16, 32; wider levels use the last row). Fitted once on a null simulation
// (notes/maxt/scripts/meff_sim.py + fit_meff.py, lambda 3, n 150-1,000) and frozen:
// ordered families (axis feature, oblique direction, CTR column, one-hot categorical):
//   pen = 2 ln m_eff, m_eff = 1 + a_L ln k, k = cutpoints tried;
// grouped categoricals (more than max_cat_to_onehot categories, sorted-ratio partitions):
//   pen = max(0, b_L (C - 1) - c_L), C = categories.
constexpr std::array<double, 6> kPselA = {0.65, 0.97, 1.60, 2.51, 5.37, 14.17};
constexpr std::array<double, 6> kPselB = {0.50, 0.43, 0.35, 0.28, 0.23, 0.07};
constexpr std::array<double, 6> kPselC = {0.60, 0.65, 1.15, 2.60, 5.85, 2.75};

inline std::size_t psel_row(std::size_t n_leaves) noexcept {
    std::size_t r = 0U;
    while (r + 1U < kPselA.size() && (std::size_t{1} << (r + 1U)) <= n_leaves) {
        ++r;
    }
    return r;
}

inline double psel_pen_ordered(double k, std::size_t n_leaves) noexcept {
    if (!(k > 1.0)) {
        return 0.0;
    }
    return 2.0 * detm::log_det(1.0 + kPselA[psel_row(n_leaves)] * detm::log_det(k));
}

inline double psel_pen_cat(std::size_t n_cats, int max_onehot, std::size_t n_leaves) noexcept {
    if (n_cats <= static_cast<std::size_t>(std::max(max_onehot, 0))) {
        return psel_pen_ordered(static_cast<double>(n_cats), n_leaves);
    }
    const std::size_t r = psel_row(n_leaves);
    return std::max(0.0, kPselB[r] * static_cast<double>(n_cats - 1U) - kPselC[r]);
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

// MITER_EXP_EBCAT: unset / "0" = off, "1" = on, or a comma list of 1, ctr, ctr=trend, pen, smooth
// ("full" = 1,ctr,pen,smooth).
SymmetricWorkspace::EbcatConfig ebcat_config_from_env() {
    SymmetricWorkspace::EbcatConfig cfg;
    const char* v = std::getenv("MITER_EXP_EBCAT"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return cfg;
    }
    const std::string s(v);
    cfg.on = true;
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        const bool full = tok == "full";
        const bool trend = tok == "ctr=trend";
        cfg.ctr = cfg.ctr || full || tok == "ctr" || trend;
        cfg.ctr_trend = cfg.ctr_trend || trend;
        cfg.pen = cfg.pen || full || tok == "pen";
        cfg.smooth = cfg.smooth || full || tok == "smooth";
        if (!full && !trend && tok != "1" && tok != "ctr" && tok != "pen" && tok != "smooth") {
            throw std::invalid_argument("MITER_EXP_EBCAT: expected 0, 1, full or a comma list of "
                                        "1, ctr, ctr=trend, pen, smooth; got " +
                                        s);
        }
        pos = end + 1U;
    }
    if (exp_fast::cfg().notrend) {
        cfg.ctr_trend = false;
    }
    return cfg;
}

bool ebcat_from_env() {
    return ebcat_config_from_env().on;
}

// MITER_EXP_OBL_QBINS: unset / "0" = off, "1" = on.
bool obl_qbins_from_env() {
    const char* v = std::getenv("MITER_EXP_OBL_QBINS"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return false;
    }
    if (std::string(v) == "1") {
        return true;
    }
    throw std::invalid_argument("MITER_EXP_OBL_QBINS: expected 0 or 1, got " + std::string(v));
}

// MITER_EXP_OBLW: unset / "0" = off, "w" = weighted feature choice, "g" = gradient weights,
// "wg" = both (SymmetricWorkspace::oblw).
int oblw_from_env() {
    const char* v = std::getenv("MITER_EXP_OBLW"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return 0;
    }
    const std::string s(v);
    if (s == "w") {
        return 1;
    }
    if (s == "g") {
        return 2;
    }
    if (s == "wg") {
        return 3;
    }
    throw std::invalid_argument("MITER_EXP_OBLW: expected 0, w, g or wg, got " + s);
}

int smallh_from_env() {
    const char* v = std::getenv("MITER_EXP_SMALLH"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return 0;
    }
    const std::string s(v);
    int mode = 0;
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (tok == "1") {
            mode |= 1;
        } else if (tok == "eb") {
            mode |= 1 | 2;
        } else if (tok == "nocap") {
            mode |= 1 | 4;
        } else {
            throw std::invalid_argument(
                "MITER_EXP_SMALLH: expected 0, 1, eb, nocap or a comma list of them, got " + s);
        }
        pos = end + 1U;
    }
    if (ugain_config_from_env().mode != 3) {
        throw std::invalid_argument("MITER_EXP_SMALLH needs MITER_EXP_UGAIN=pq");
    }
    return mode;
}

SymmetricWorkspace::BrdConfig brd_config_from_env() {
    SymmetricWorkspace::BrdConfig cfg;
    const char* v = std::getenv("MITER_EXP_BRD"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return cfg;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (tok == "units") {
            cfg.units = true;
        } else if (tok == "phi") {
            cfg.phi = true;
        } else if (tok == "sparsebin") {
            cfg.sparsebin = true;
        } else if (tok == "stop") {
            cfg.stop = true;
        } else if (tok == "stopv") {
            cfg.stop = cfg.stopv = true; // stop also beside a validation set's early stopping
        } else if (tok == "mccal") {
            cfg.mccal = true;
        } else if (tok == "catsc") {
            cfg.catsc = true;
        } else if (tok == "obl") {
            cfg.obl = true;
        } else if (tok == "wy") {
            cfg.wy = true;
        } else if (tok == "ebdq") {
            cfg.ebdq = true;
        } else if (tok == "bp") {
            cfg.bp = true;
        } else if (tok == "oblkne") {
            cfg.oblkne = true;
        } else if (tok == "ebdqw") {
            cfg.ebdqw = true;
        } else if (tok == "oblraw") {
            cfg.oblraw = true;
        } else if (tok == "obldual0") {
            cfg.obldual0 = true;
        } else if (tok == "oblnan0") {
            cfg.oblnan0 = true;
        } else if (tok == "oblfine") {
            cfg.oblfine = true;
            cfg.obldual0 = true; // the dual quantile copies leave the oblique pool
        } else if (tok == "pair") {
            cfg.pair = true;
        } else if (tok == "pairall") {
            cfg.pairall = true;
        } else if (tok == "obledge") {
            cfg.obledge = true;
        } else if (tok == "obltop") {
            cfg.obltop = true;
        } else if (tok == "oblfaith") {
            cfg.oblraw = cfg.obldual0 = cfg.oblnan0 = true;
        } else if (tok == "ksmyth") {
            cfg.ksmyth = true;
        } else if (tok == "welch") {
            cfg.welch = true;
        } else if (tok == "pbox") {
            cfg.pbox = true;
        } else if (tok == "regfaith") {
            cfg.ksmyth = cfg.welch = cfg.pbox = true;
        } else if (tok == "step") {
            cfg.step = true;
        } else if (tok == "catfix") {
            cfg.catfix = true;
        } else if (tok == "ctrbrd") {
            cfg.ctrbrd = true;
        } else if (tok == "catdf") {
            cfg.catdf = true;
        } else if (tok == "catpool") {
            cfg.catpool = true;
        } else if (tok == "catbin") {
            cfg.catbin = true;
        } else if (tok == "catcomb") {
            cfg.catcomb = true;
        } else if (tok == "sbtau") {
            cfg.sbtau = true;
        } else if (tok == "shexbp") {
            cfg.shexbp = true;
        } else if (tok == "deff") {
            cfg.deff = true;
        } else if (tok == "raw") {
            cfg.raw = true;
        } else if (tok == "hub") {
            cfg.hub = true;
        } else if (tok == "f8") {
            cfg.f8 = true;
        } else if (tok == "wbar") {
            cfg.wbar = true;
        } else if (tok == "wpair") {
            cfg.wpair = true;
        } else if (tok == "pairmt") {
            cfg.pairmt = true;
        } else if (tok == "nolam") {
            cfg.nolam = true;
        } else if (tok == "rawmono") {
            cfg.rawmono = true;
        } else if (tok == "rawnores") {
            cfg.rawnores = true;
        } else if (tok == "rawmono2") {
            cfg.rawmono2 = true;
        } else if (tok == "regcap8") {
            cfg.regcap8 = true;
        } else if (tok == "nominh") {
            cfg.nominh = true;
        } else if (tok == "ipi_bin") {
            cfg.ipi_bin = true;
        } else if (tok == "ctrnoj") {
            cfg.ctrbrd = cfg.ctrnoj = true; // ctrbrd without the J (Sidak) charge
        } else if (tok == "paircat") {
            cfg.paircat = true;
        } else if (tok == "catanova") {
            cfg.catanova = true;
            cfg.catfix = true; // the prototype's ranking: ordered binaries, 0.5 q^2 T_shr for ANOVA
        } else if (tok == "core") {
            cfg.wy = cfg.ebdq = cfg.bp = true;
        } else if (tok == "all") {
            cfg.units = cfg.phi = cfg.sparsebin = cfg.stop = cfg.mccal = cfg.catsc = cfg.obl = true;
        } else {
            throw std::invalid_argument("MITER_EXP_BRD: expected 0, all or a comma list of units, "
                                        "phi, sparsebin, stop, stopv, mccal, catsc, obl, wy, ebdq, "
                                        "bp, core, step, ebdqw, oblkne, oblraw, obldual0, oblnan0, "
                                        "oblfine, pair, pairall, obledge, obltop, oblfaith, "
                                        "ksmyth, welch, pbox, regfaith, catfix, "
                                        "catanova, paircat, catdf, catpool, catbin, catcomb, "
                                        "ctrbrd, ctrnoj, sbtau, shexbp, "
                                        "deff, raw, hub, f8, wbar, wpair, pairmt, nolam, rawmono, "
                                        "rawnores, rawmono2, regcap8, nominh, ipi_bin, got " +
                                        s);
        }
        pos = end + 1U;
    }
    const bool pq = ugain_config_from_env().mode == 3;
    if ((cfg.ksmyth || cfg.welch || cfg.pbox) && !pq) {
        throw std::invalid_argument(
            "MITER_EXP_BRD: ksmyth, welch, pbox and regfaith need MITER_EXP_UGAIN=pq");
    }
    if ((cfg.phi || cfg.sparsebin || cfg.catsc) && !pq) {
        throw std::invalid_argument(
            "MITER_EXP_BRD: phi, sparsebin and catsc need MITER_EXP_UGAIN=pq");
    }
    if (cfg.catsc && smallh_from_env() == 0) {
        throw std::invalid_argument("MITER_EXP_BRD: catsc needs MITER_EXP_SMALLH");
    }
    // mccal's per-class streams hold MAXT's SFLIP bar, or wy's own bar when wy is on (wy turns
    // MAXT's stop and shadows off, so MAXT is not needed beside it).
    if (cfg.mccal && !maxt_config_from_env().on && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: mccal needs MITER_EXP_MAXT or wy (or core)");
    }
    if (cfg.stop && !maxt_config_from_env().on && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: stop needs MITER_EXP_MAXT or the wy token");
    }
    if ((cfg.ebdq || cfg.bp) && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: ebdq and bp need wy (or use core)");
    }
    if (cfg.ebdqw && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: ebdqw needs wy (or core)");
    }
    if (cfg.ebdqw) {
        cfg.ebdq = true; // the EBDQ machinery (lookahead to K_hat, keep K_hat); ebdqw's K_hat
    }
    if (cfg.pair && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: pair needs wy (or core)");
    }
    if (cfg.pairall && !cfg.pair) {
        throw std::invalid_argument("MITER_EXP_BRD: pairall needs pair");
    }
    if (cfg.paircat && !cfg.pair) {
        throw std::invalid_argument("MITER_EXP_BRD: paircat needs pair");
    }
    if (cfg.wbar && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: wbar needs wy (or core)");
    }
    if ((cfg.wpair || cfg.pairmt) && !cfg.pair) {
        throw std::invalid_argument("MITER_EXP_BRD: wpair and pairmt need pair");
    }
    if (cfg.step && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: step needs wy (or core)");
    }
    if (cfg.ctrbrd && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: ctrbrd needs wy (or core)");
    }
    if (cfg.catanova && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: catanova needs wy (or core)");
    }
    if (cfg.catdf && !cfg.catanova) {
        throw std::invalid_argument("MITER_EXP_BRD: catdf needs catanova");
    }
    if (cfg.catpool && !cfg.catanova) {
        throw std::invalid_argument("MITER_EXP_BRD: catpool needs catanova");
    }
    if (cfg.catbin && !cfg.catpool) {
        throw std::invalid_argument("MITER_EXP_BRD: catbin needs catpool");
    }
    if (cfg.catcomb && !cfg.catanova) {
        throw std::invalid_argument("MITER_EXP_BRD: catcomb needs catanova");
    }
    if (cfg.sbtau && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: sbtau needs wy (or core)");
    }
    if (cfg.shexbp && !cfg.bp) {
        throw std::invalid_argument("MITER_EXP_BRD: shexbp needs bp (or core)");
    }
    if (cfg.deff && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: deff needs wy (or core)");
    }
    if (cfg.raw && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: raw needs wy (or core)");
    }
    if (cfg.hub && !cfg.bp) {
        throw std::invalid_argument("MITER_EXP_BRD: hub needs bp (or core)");
    }
    if (cfg.nominh && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: nominh needs wy (or core)");
    }
    if ((cfg.rawmono || cfg.rawnores || cfg.rawmono2) && !cfg.raw) {
        throw std::invalid_argument("MITER_EXP_BRD: rawmono, rawnores and rawmono2 need raw");
    }
    if (static_cast<int>(cfg.rawmono) + static_cast<int>(cfg.rawnores) +
            static_cast<int>(cfg.rawmono2) > 1) {
        throw std::invalid_argument(
            "MITER_EXP_BRD: rawmono, rawnores and rawmono2 exclude each other");
    }
    if (cfg.nolam && !cfg.units) {
        throw std::invalid_argument("MITER_EXP_BRD: nolam needs units");
    }
    if (cfg.f8 && !cfg.catanova) {
        throw std::invalid_argument("MITER_EXP_BRD: f8 needs catanova");
    }
    if (cfg.catfix && !cfg.wy) {
        throw std::invalid_argument("MITER_EXP_BRD: catfix needs wy (or core)");
    }
    if ((cfg.oblraw || cfg.obldual0 || cfg.oblnan0 || cfg.oblfine || cfg.obledge || cfg.obltop) &&
        !cfg.obl) {
        throw std::invalid_argument("MITER_EXP_BRD: oblraw, obldual0, oblnan0, oblfine, obledge, "
                                    "obltop and oblfaith need obl");
    }
    if (cfg.wy && !pq) {
        // The level's p-values are MITER_EXP_A1's look-elsewhere p-values on the pooled-noise
        // debiased gains of MITER_EXP_UGAIN=pq. MITER_EXP_A1 itself is optional: unset, wy uses
        // A1's p-values as MITER_EXP_A1=sf ranks them (SymmetricWorkspace::prepare), and wy turns
        // A1-SF's recalibration off either way.
        throw std::invalid_argument("MITER_EXP_BRD: wy / core need MITER_EXP_UGAIN=pq");
    }
    return cfg;
}

double smallh_loss_r(Objective objective) noexcept {
    switch (objective) {
    case Objective::Binary:
        return 1.0;
    case Objective::Multiclass:
        return 0.5;
    case Objective::Regression:
        break;
    }
    return 0.0;
}

void validate_exp_switches_from_env() {
    (void)smallh_from_env();
    (void)obl_qbins_from_env();
    (void)oblw_from_env();
    (void)ebcat_from_env();
    (void)loo_f_from_env();
    (void)a2_from_env();
    const int ug = ugain_config_from_env().mode;
    const auto mcfg = maxt_config_from_env();
    (void)u2_config_from_env(ug, mcfg.psel, mcfg.on);
    (void)brd_config_from_env();
    (void)exp_mc::mc_mode_from_env(); // MITER_EXP_MC
}

void SymmetricWorkspace::prepare(const Dataset& ds, const Params& params) {
    // MITER_EXP_MC=shex: mc_k stacked class copies of the rows (positions), mc_k root leaves.
    const std::size_t n_rows = ds.n_rows();
    const std::size_t n = n_rows * mc_k;
    samp_codes.clear();
    samp_codes_stride = 0U;
    compact_trees = compact_trees_enabled();
    v41_dev_ema.clear(); // v41 mckpe: a fit starts its own running evidence
    v41_dev_n = 0U;
    int d = (params.max_depth > 0) ? params.max_depth : default_symmetric_depth(n_rows);
    // RELAY RAW's cap clamp: 6; MITER_EXP_BRD=regcap8, regression: up to 8 by the cap's own
    // formula on the fit's rows (raw_select's n_root <= n_rows, so its cap fits under this).
    raw_cap_max = 6U;
    if (brd_config_from_env().regcap8 && raw_reg_hint) {
        const auto nd = static_cast<double>(n_rows);
        const double pf = static_cast<double>(std::max<std::size_t>(ds.n_input_features(), 1U));
        const double big_m = std::max(2.0, pf * (nd - 1.0));
        const double capd =
            std::floor(std::log2(std::max(1.0, nd / (2.0 * detm::log_det(big_m)))));
        raw_cap_max = static_cast<std::size_t>(std::clamp(capd, 6.0, 8.0));
    }
    if (params.max_depth <= 0 && mc_k == 1U && brd_config_from_env().raw) {
        // MITER_EXP_BRD=raw: room for RELAY RAW's cap (at most 6; regcap8: raw_cap_max)
        d = std::max(d, static_cast<int>(raw_cap_max));
    }
    max_depth = static_cast<std::size_t>(std::clamp(d, 1, 8));
    max_level_leaves = mc_k << (max_depth - 1U);
    // Per-leaf level buffers: every (class, leaf) cell of a tree (at least the old 256).
    const std::size_t cells = std::max<std::size_t>(mc_k << max_depth, 256U);
    ug_leaf_q_buf.assign(cells, 0.0);
    ug_phi.assign(cells, 0.0);
    ug_mu.assign(cells, 0.0);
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
    if (exp_fast::cfg().f32hist) {
        axis_hists_f32.resize(axis_multi_hists.size());
    } else {
        axis_hists_f32.clear();
    }
    const std::size_t wave_slots = (max_chunks > 1U) ? std::min(max_chunks, kWaveChunks) : 0U;
    wave_hists.resize(wave_slots * max_level_leaves * 256U);

    ucfg = ugain_config_from_env();
    // Build EFB bundles FIRST so bundled member features do not reserve unused slots in
    // prev_axis_hists. MITER_EXP_UGAIN: no bundles (an expanded member has no Q histogram).
    std::size_t total_bins = 0U;
    if (ucfg.mode > 0) {
        Params no_efb = params;
        no_efb.efb = false;
        build_efb_bundles(ds, no_efb, *this, total_bins);
    } else {
        build_efb_bundles(ds, params, *this, total_bins);
    }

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
    // MITER_EXP_UGAIN keeps a second set (the Q histograms) within the same budget.
    const std::size_t prev_sets = (ucfg.mode > 0) ? 2U : 1U;
    use_axis_sub =
        !(ucfg.mode > 0 && ucfg.nosub) && (max_prev_leaves > 0U) && (prev_axis_total_bins > 0U) &&
        (prev_sets * prev_axis_total_bins * max_prev_leaves * sizeof(HistBin) <= kAxisPrevBytes);
    if (const char* wd = std::getenv("MITER_EXP_WIDE_DIAG"); // NOLINT(concurrency-mt-unsafe)
        wd != nullptr && *wd != '\0' && *wd != '0') {
        // Diagnostic only (notes/wide_fix_v4 item 4): the subtraction budget of this fit.
        (void)std::fprintf(stderr,
                           "wide_diag prepare: p=%zu bundles=%zu total_bins=%zu prev_sets=%zu "
                           "max_prev_leaves=%zu need_MiB=%.1f use_axis_sub=%d\n",
                           ds.n_features(), efb_bundles.size(), prev_axis_total_bins, prev_sets,
                           max_prev_leaves,
                           static_cast<double>(prev_sets * prev_axis_total_bins * max_prev_leaves *
                                               sizeof(HistBin)) /
                               1048576.0,
                           use_axis_sub ? 1 : 0);
    }
    // MITER_EXP_UGAIN's Q buffers are sized here and allocated by the first tree that reads Q
    // (SymmetricWorkspace::ug_skip_q: a fit whose trees never read Q never allocates them).
    ug_qprev.clear();
    ug_qprev_n = 0U;
    if (use_axis_sub) {
        prev_axis_hists.resize(prev_axis_total_bins * max_prev_leaves);
        if (exp_fast::cfg().f32hist) {
            prev_hists_f32.resize(prev_axis_hists.size());
        } else {
            prev_hists_f32.clear();
        }
        if (ucfg.mode > 0) {
            ug_qprev_n = prev_axis_total_bins * max_prev_leaves;
        }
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

    oblw = oblw_from_env();
    if ((oblw & 1) != 0) {
        oblw_score.assign(ds.n_features(), 0.0);
    } else {
        oblw_score.clear();
    }
    obl_qbins = obl_qbins_from_env();
    if (obl_qbins) {
        qb_buf.resize(3U * max_threads * n);
    } else {
        qb_buf.clear();
    }
    qcfg = qhist_config_from_env();
    q_int = false;
    loo_f = loo_f_from_env();
    a2 = a2_from_env();
    if (loo_f && qcfg.bits > 0) {
        throw std::invalid_argument("MITER_EXP_LOO_F cannot be combined with MITER_EXP_QHIST");
    }
    if (a2 > 0 && qcfg.bits > 0) {
        throw std::invalid_argument("MITER_EXP_A2 cannot be combined with MITER_EXP_QHIST");
    }
    if (ucfg.mode > 0) {
        if (qcfg.bits > 0) {
            throw std::invalid_argument("MITER_EXP_UGAIN cannot be combined with MITER_EXP_QHIST");
        }
        ug_qhist_n = axis_multi_hists.size();
        ug_qobl_n = oblique_thread_hists.size();
        ug_g2_n = n;
        ug_proj.resize(max_threads * n);
    } else {
        ug_qhist_n = 0U;
        ug_qobl_n = 0U;
        ug_g2_n = 0U;
        ug_proj.clear();
    }
    ug_qhist.clear();
    ug_qobl.clear();
    ug_g2.clear();
    ug_skip_q = false;
    ug_leaf_q = nullptr;
    ebcat = ebcat_config_from_env();
    ebcat_v_cur = -1.0;
    ug_pq_active = false;
    if (ebcat.on && qcfg.bits > 0) {
        throw std::invalid_argument("MITER_EXP_EBCAT cannot be combined with MITER_EXP_QHIST");
    }
    maxt = maxt_config_from_env();
    u2 = u2_config_from_env(ucfg.mode, maxt.psel, maxt.on);
    if (u2.a1 == 0 && brd_config_from_env().wy) {
        // MITER_EXP_BRD=wy without MITER_EXP_A1: wy's p-values are A1's, ranked as with
        // MITER_EXP_A1=sf (-2 ln p_adj); its SFLIP recalibration stays off under wy.
        u2.a1 = 3;
    }
    a1_codes.clear();
    // Also for PSEL: its look-elsewhere counts are the codes that hold training rows (audit
    // 2026-12-07 LEAF #1/#2), not the encoder's or the binner's code range.
    if (u2.a1 > 0 || maxt.psel) {
        const std::size_t p = ds.n_features();
        a1_codes.assign(p, 0.0);
        const std::uint8_t* bins = ds.bins_col_major().data();
        for (std::size_t f = 0; f < p; ++f) {
            const bool is_cat = ds.feature_kinds()[f] == FeatureKind::Categorical;
            const int skip = is_cat ? -1 : static_cast<int>(ds.binner(f).nan_bin());
            std::array<bool, 256> seen{};
            const std::uint8_t* col = bins + f * n_rows;
            for (std::size_t i = 0; i < n_rows; ++i) {
                seen[col[i]] = true;
            }
            int cnt = 0;
            for (int b = 0; b < 256; ++b) {
                cnt += (seen[static_cast<std::size_t>(b)] && b != skip) ? 1 : 0;
            }
            a1_codes[f] = static_cast<double>(cnt);
        }
    }
    for (std::size_t c = 0; c < kA1SfClasses; ++c) {
        for (std::size_t dd = 0; dd < kA1SfDepths; ++dd) {
            a1sf_logv[c][dd].clear();
            a1sf_cens[c][dd] = 0.0;
            a1sf_cal[c][dd] = exp_a1::SfCal{};
        }
    }
    const int sh_mode = smallh_from_env();
    smallh = sh_mode > 0;
    smallh_eb = (sh_mode & 2) != 0;
    smallh_nocap = (sh_mode & 4) != 0;
    brd = brd_config_from_env();
    obl_wh.reset();
    if (brd.obl && qb_buf.empty()) {
        qb_buf.resize(3U * max_threads * n); // MITER_EXP_BRD=obl: the hybrid edges' sort buffer
    }
    brd_u_ratio = 0.0; // the booster sets it (BRD phi)
    brd_reg = false;   // the booster sets it (regfaith)
    brd_k4cat = 0.0;
    brd_k4bin = 0.0;
    brd_dev = 0.0;
    brd_q = 0.0;
    sh_hcap = 0.0;
    sh_r = 0.0; // the booster sets the loss's R
    maxt_stream = 0U;
    maxt_loaded = 0U;
    maxt_round = static_cast<std::size_t>(-1);
    maxt_streams.clear();
    brd_streams.clear(); // MITER_EXP_BRD=wy / ebdq: per fit
    brd_votes.clear();
    brd_wsum.fill(0.0);
    brd_wn = 0U;
    maxt_in_cal = false;
    maxt_calibrated = false;
    maxt_last_cal = 0U;
    maxt_tau.fill(0.0);
    maxt_raw.fill(0.0);
    maxt_nu.fill(0.0);
    maxt_cnt.fill(0);
    if (qcfg.bits > 0) {
        q_axis.resize(axis_multi_hists.size());
        q_prev.resize(prev_axis_hists.size());
        q_obl.resize(multi_hists.size());
        q_obl1.resize(oblique_thread_hists.size());
        small_qw.resize(small_g.size());
    }

    const std::size_t final_leaves = mc_k << max_depth;
    chunk_leaf_g.resize(max_chunks * final_leaves);
    chunk_leaf_h.resize(max_chunks * final_leaves);
    chunk_leaf_c.resize(max_chunks * final_leaves);
}

namespace {

/// MITER_EXP_BRD=deff: the fit's tight-X-cluster partition (built once per dataset, from the raw
/// input numeric columns, MITER_EXP_BRD=oblraw's copy, and the categorical columns' bins; without
/// raw values only the categorical columns count) and the design effect of a level's residuals
/// over its positions t (class t / n_per under shex; rows with in_b[t] != 0 left out).
double deff_of_level(const Dataset& ds, exp_deff::Partition& part, std::size_t n_root,
                     std::size_t mck, const std::uint32_t* rows, bool is_contiguous, const float* g,
                     const float* h, const LeafId* leaf_ids, const std::uint8_t* in_b,
                     std::size_t n_lv) {
    const std::size_t n = ds.n_rows();
    if (!part.built || part.key != static_cast<const void*>(&ds) || part.key_n != n) {
        std::vector<std::vector<double>> zc;
        for (std::size_t j = 0; j < ds.n_num_features(); ++j) {
            const double* x = ds.raw_num_col(j);
            if (x == nullptr) {
                break;
            }
            zc.push_back(exp_deff::standardize(x, n));
        }
        const std::size_t pn = zc.size();
        std::vector<double> zrm(n * pn);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < pn; ++c) {
                zrm[i * pn + c] = zc[c][i];
            }
        }
        const auto& cats = ds.cat_feature_indices();
        const std::size_t pc = cats.size();
        std::vector<std::uint32_t> crm(n * pc);
        const std::uint8_t* bins = ds.bins_col_major().data();
        for (std::size_t c = 0; c < pc; ++c) {
            const std::uint8_t* col = bins + cats[c] * n;
            for (std::size_t i = 0; i < n; ++i) {
                crm[i * pc + c] = col[i];
            }
        }
        part = exp_deff::build(n, pn, zrm, pc, crm);
        part.key = static_cast<const void*>(&ds);
        part.key_n = n;
    }
    if (!(part.m_bar > 1.05)) {
        return 1.0;
    }
    std::vector<double> G(n_lv, 0.0);
    std::vector<double> H(n_lv, 0.0);
    for (std::size_t t = 0; t < n_root; ++t) {
        if (in_b != nullptr && in_b[t] != 0U) {
            continue;
        }
        G[leaf_ids[t]] += static_cast<double>(g[t]);
        H[leaf_ids[t]] += static_cast<double>(h[t]);
    }
    std::vector<double> mu(n_lv, 0.0);
    for (std::size_t l = 0; l < n_lv; ++l) {
        mu[l] = (H[l] > 0.0) ? G[l] / H[l] : 0.0;
    }
    std::vector<double> zr(mck * n, std::numeric_limits<double>::quiet_NaN());
    const std::size_t n_per = n_root / mck;
    for (std::size_t t = 0; t < n_root; ++t) {
        if (in_b != nullptr && in_b[t] != 0U) {
            continue;
        }
        const std::size_t r = is_contiguous ? t : rows[t];
        const std::size_t k = t / n_per;
        const auto hv = static_cast<double>(h[t]);
        const double res = static_cast<double>(g[t]) - hv * mu[leaf_ids[t]];
        zr[k * n + r] = res / std::sqrt(std::max(hv, 1e-12));
    }
    return exp_deff::excess_deff(part, n, mck, zr);
}

/// MITER_EXP_BRD=ksmyth: the per-leaf sums of exp_brd::KsLeaf over the level's rows t (rows with
/// in_b[t] != 0 left out), r = g - h G / H of the row's leaf.
void ks_leaf_sums(std::size_t n_lv, std::size_t n_root, const float* g, const float* h,
                  const LeafId* leaf_ids, const std::uint8_t* in_b, exp_brd::KsLeaf* out) {
    LeafBuf<double> G(leaf_buf_n(n_lv));
    for (std::size_t l = 0; l < n_lv; ++l) {
        out[l] = exp_brd::KsLeaf{};
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        if (in_b != nullptr && in_b[t] != 0U) {
            continue;
        }
        const std::size_t l = leaf_ids[t];
        const auto hv = static_cast<double>(h[t]);
        out[l].cnt += 1.0;
        out[l].H += hv;
        out[l].H2 += hv * hv;
        G[l] += static_cast<double>(g[t]);
    }
    LeafBuf<double> mu(leaf_buf_n(n_lv));
    for (std::size_t l = 0; l < n_lv; ++l) {
        mu[l] = (out[l].H > 0.0) ? G[l] / out[l].H : 0.0;
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        if (in_b != nullptr && in_b[t] != 0U) {
            continue;
        }
        const std::size_t l = leaf_ids[t];
        const auto hv = static_cast<double>(h[t]);
        if (!(hv > 0.0)) {
            continue;
        }
        const double r = static_cast<double>(g[t]) - hv * mu[l];
        const double r2 = r * r;
        out[l].S += r2;
        out[l].A2 += r2 / hv;
        out[l].A4 += (r2 * r2) / (hv * hv);
    }
}

/// Adds the finished symmetric tree's leaf value to the training score of each out-of-bag row,
/// routing CTR levels by the rows' ordered-CTR sides (`oob_ctr_bits`) and every other level with
/// the evaluator's predicates on the quantized codes. Rows are independent: the result does not
/// depend on the thread count.
void add_oob_scores_ordered_ctr(const Dataset& ds, const Tree& tree, const TreeWorkspace& ws,
                                std::size_t depth, const double* leaf_vals, double* train_scores) {
    const std::size_t n = ds.n_rows();
    // Axis and oblique levels exist only with numeric features, so the codes are there.
    const std::int16_t* codes = ds.codes_col_major().data();
    const std::uint8_t* bins = ds.bins_col_major().data();
    const std::uint8_t* ctr_bits = ws.oob_ctr_bits.data();
    const auto& f2n = ws.feature_to_num_idx;
    for (const std::uint32_t r : ws.oob_rows) {
        std::size_t leaf = 0U;
        for (std::size_t d = 0U; d < depth; ++d) {
            // The level's split: node d (oblivious form) or the level's first node (full form).
            const Node& nd = tree.nodes[tree.oblivious ? d : (std::size_t{1} << d) - 1U];
            std::size_t right = 0U;
            if (nd.kind == NodeKind::Axis) {
                const std::uint16_t u =
                    Q16Quantizer::to_unsigned_code(codes[f2n[nd.feature] * n + r]);
                right = (u == kQ16NanCode) ? (nd.nan_go_left ? 0U : 1U)
                                           : static_cast<std::size_t>(u >= nd.threshold_u16);
            } else if (nd.kind == NodeKind::Ctr) {
                right = (ctr_bits[r] >> d) & 1U;
            } else if (nd.kind == NodeKind::Categorical) {
                const std::uint8_t code = bins[static_cast<std::size_t>(nd.feature) * n + r];
                right = cat_bitset_test(tree.cat_bitsets[nd.cat_bitset_offset], code) ? 0U : 1U;
            } else if (nd.oblique_k <= 3U && nd.oblique_fine) { // MITER_EXP_BRD=oblfine
                std::int32_t cs[3] = {0, 0, 0};
                for (std::uint8_t q = 0U; q < nd.oblique_k; ++q) {
                    cs[q] = ds.fine_codes()[f2n[nd.oblique_features[q]] * n + r];
                }
                right = oblique_fine_goes_left(nd, cs) ? 0U : 1U;
            } else if (nd.oblique_k <= 3U && nd.oblique_nan_fill) { // MITER_EXP_BRD=oblnan0
                std::int16_t cs[3] = {0, 0, 0};
                for (std::uint8_t q = 0U; q < nd.oblique_k; ++q) {
                    cs[q] = codes[f2n[nd.oblique_features[q]] * n + r];
                }
                right = oblique_fill_goes_left(nd, cs) ? 0U : 1U;
            } else if (nd.oblique_k <= 3U) {
                std::int32_t acc = 0;
                bool miss = false;
                for (std::uint8_t q = 0U; q < nd.oblique_k; ++q) {
                    const std::int16_t c = codes[f2n[nd.oblique_features[q]] * n + r];
                    miss = miss || c == kQ16SignedNanCode;
                    acc += nd.oblique_weights[q] * static_cast<std::int32_t>(c);
                }
                right = miss ? (nd.nan_go_left ? 0U : 1U)
                             : static_cast<std::size_t>(acc >= nd.threshold_i32);
            } else {
                const auto& ov = tree.oblique_overflow[nd.overflow_offset];
                std::int64_t acc = 0;
                bool miss = false;
                for (std::size_t q = 0U; q < ov.features.size(); ++q) {
                    const std::int16_t c = codes[f2n[ov.features[q]] * n + r];
                    if (c == kQ16SignedNanCode) {
                        miss = true;
                        break;
                    }
                    acc += static_cast<std::int64_t>(ov.weights[q]) * static_cast<std::int64_t>(c);
                }
                right = miss ? (nd.nan_go_left ? 0U : 1U)
                             : static_cast<std::size_t>(acc >= ov.threshold_i64);
            }
            leaf = (leaf << 1U) | right;
        }
        train_scores[r] += leaf_vals[leaf];
    }
}

} // namespace

// fit(groups=) / fit(time=) (keyed lever 2, core/exp_keyed.hpp; SPEC_CPP.md "Keyed lever 2"): the
// fit's keys and whether they support a keyed null (>= 4 groups and not all singletons, or >= 12
// eras; scalar trees only; MITER_EXP_KEYED=iid keeps the IID null). Inactive = the IID streams,
// bit for bit.
struct KeyedCtx {
    exp_keyed::KeyKind kind = exp_keyed::KeyKind::kOff;
    const std::uint32_t* unit = nullptr; // per row
    std::size_t n_units = 0U;
    bool active = false;
};

static KeyedCtx keyed_ctx(const Dataset& ds, std::size_t n_root, std::size_t mck) {
    KeyedCtx k;
    if (!ds.has_keys()) {
        return k;
    }
    k.kind = ds.has_groups() ? exp_keyed::KeyKind::kGroup : exp_keyed::KeyKind::kTime;
    k.unit = ds.has_groups() ? ds.row_groups().data() : ds.row_time().data();
    k.n_units = ds.has_groups() ? ds.n_groups() : ds.n_eras();
    k.active = mck == 1U && exp_keyed::null_mode_from_env() == exp_keyed::NullMode::kAuto &&
               exp_keyed::keyed_active(k.kind, k.n_units, n_root);
    return k;
}

// One parent level's projected null over the positions 0..n_root-1 (row rows[t] under bagging,
// else t): parent of position t = leaf[t] (nullptr: one parent, the root). Prepared once per
// refreshed level (R6 F6: the time block length is computed here, once).
static exp_keyed::ProjectedNull keyed_prepare(const KeyedCtx& kc, const float* g, const float* h,
                                              const LeafId* leaf, std::size_t n_root,
                                              const std::uint32_t* rows, bool bagging) {
    std::vector<double> gd(n_root);
    std::vector<double> hd(n_root);
    std::vector<std::uint32_t> unit(n_root);
    std::vector<std::uint32_t> lid(n_root, 0U);
    std::size_t n_leaves = 1U;
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = bagging ? rows[t] : t;
        gd[t] = static_cast<double>(g[r]);
        hd[t] = static_cast<double>(h[r]);
        unit[t] = kc.unit[r];
        if (leaf != nullptr) {
            lid[t] = leaf[t];
            n_leaves = std::max<std::size_t>(n_leaves, static_cast<std::size_t>(leaf[t]) + 1U);
        }
    }
    return {kc.kind, unit, kc.n_units, gd, hd, lid, n_leaves};
}

// One draw of `pn` into per-row gradients gp (hp = h: the projected null keeps the curvatures).
// Throws std::logic_error if a parent's gradient total moved (SPEC's 1e-12 check, in double).
static void keyed_draw(const exp_keyed::ProjectedNull& pn, std::uint64_t& state, const float* h,
                       std::size_t n_root, const std::uint32_t* rows, bool bagging, float* gp,
                       float* hp) {
    std::vector<double> gd;
    std::vector<double> q;
    pn.draw(state, gd, q);
    if (!pn.conserves(gd)) {
        throw std::logic_error("keyed null: a parent's gradient total was not preserved");
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = bagging ? rows[t] : t;
        gp[r] = static_cast<float>(gd[t]);
        hp[r] = h[r];
    }
}

// MITER_EXP_BRD=raw: a depth probe's state (SymmetricWorkspace::raw_state): the forced splits of
// the levels above the probed one and, at the probed level, the family maxima U (axis /
// categorical, oblique, pair; 0: none) and each family's best split.
struct RawProbeState {
    std::array<SymSplitChoice, 8> forced{};
    std::array<double, 3> u{};
    std::array<SymSplitChoice, 3> win{};
    bool reached = false;
    // MITER_EXP_FAST=rawfast: skip pair in null perms when u0 is far above H(n_pairs) or cannot
    // affect an already-lost rank check.
    double raw_u0_target = -1.0;
    bool raw_skip_pair_null = false;
    bool ids_only = false;
};

// MITER_EXP_BRD=raw: the RELAY RAW selection (see grow_symmetric_tree's use). Probes run as WY
// shadows (maxt_in_cal: no calibration, no CTR registration, no model state) with the levels
// above the probed one forced to the observed path's splits.
static std::size_t raw_select(const Dataset& ds, const float* g, const float* h,
                              const Params& params, std::size_t tree_index, TreeWorkspace& ws,
                              std::size_t n_root, bool bagging, const CtrGrowContext* ctr_ctx) {
    SymmetricWorkspace& sym = ws.sym;
    const std::size_t n = ds.n_rows();
    const std::uint32_t* rows = ws.row_indices.data();
    const auto row_of = [&](std::size_t t) { return bagging ? rows[t] : t; };
    std::string log = "raw";
    if (n_root < 2U) {
        sym.raw_log = log + " k=1 (n<2)";
        return 1U;
    }
    bool constant = true;
    double sum_h = 0.0;
    for (std::size_t t = 0; t < n_root; ++t) {
        constant = constant && g[row_of(t)] == g[row_of(0)];
        sum_h += static_cast<double>(h[row_of(t)]);
    }
    if (constant) {
        sym.raw_log = log + " k=1 (constant target)";
        return 1U;
    }
    const auto nd = static_cast<double>(n_root);
    const double pf = static_cast<double>(std::max<std::size_t>(ds.n_input_features(), 1U));
    const double big_m = std::max(2.0, pf * (nd - 1.0));
    const double capd = std::floor(std::log2(std::max(1.0, nd / (2.0 * detm::log_det(big_m)))));
    const auto cap = static_cast<std::size_t>(
        std::clamp(capd, 1.0, static_cast<double>(sym.raw_cap_max))); // 6 unless regcap8
    const bool is_bin = !sym.brd_reg;

    auto st = std::make_shared<RawProbeState>();
    sym.raw_state = st;
    sym.raw_probe = true;
    const bool saved_in_cal = sym.maxt_in_cal;
    sym.maxt_in_cal = true;
    std::vector<float> gp(n, 0.0F);
    std::vector<float> hp(n, 0.0F);
    const auto probe = [&](std::size_t level, const float* gg, const float* hh) {
        sym.raw_level = level;
        st->reached = false;
        st->u = {0.0, 0.0, 0.0};
        st->win = {};
        (void)grow_symmetric_tree(ds, gg, hh, params, tree_index, ws, n_root, bagging, nullptr,
                                  ctr_ctx);
        return st->reached;
    };
    const auto occupied = [&](const std::vector<LeafId>& ids) {
        std::vector<char> seen(std::size_t{1} << 16U, 0);
        std::size_t c = 0U;
        for (const LeafId l : ids) {
            c += (seen[l] == 0) ? 1U : 0U;
            seen[l] = 1;
        }
        return c;
    };
    std::vector<LeafId> ids(n_root, 0U);
    std::vector<LeafId> next_ids;
    const auto seed = static_cast<std::uint64_t>(params.random_state);
    struct Lv {
        bool ok = false;
        int win = 0;
        double horizon = 1.0;
        bool after = false; // MITER_EXP_V41=rawlog: logged past the first failed level
    };
    std::vector<Lv> levels;
    const bool v41_log = exp_v41::cfg().rawlog;
    bool v41_stopped = false;
    const KeyedCtx kc = keyed_ctx(ds, n_root, sym.mc_k);
    const double raw_alpha =
        !exp_stat_hp::cfg().on
            ? 0.05
            : ((exp_stat_hp::cfg().dfcost < 0.75) ? 0.12
               : (exp_stat_hp::cfg().dfcost > 1.25) ? 0.025
                                                    : 0.05);
    const bool raw_fast = exp_fast::cfg().rawfast;
    const bool raw_cent = exp_fast::cfg().rawcent;
    const float* gc = g;
    const float* hc = h;
    std::vector<float> gc_buf(raw_cent ? n : 0U, 0.0F);
    std::vector<float> hc_buf(raw_cent ? n : 0.0F);
    const auto build_centered_gh = [&](const std::vector<LeafId>& leaf_ids_cur,
                                       std::size_t n_leaves_cur) {
        if (is_bin) {
            double s_pos = 0.0;
            double s_neg = 0.0;
            std::size_t c_pos = 0U;
            std::size_t c_neg = 0U;
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t r = row_of(t);
                const double gr = static_cast<double>(g[r]);
                const double hr = static_cast<double>(h[r]);
                if (hr > 0.0 && gr < 0.0) {
                    s_pos += -hr / gr;
                    ++c_pos;
                } else if (hr > 0.0 && gr > 0.0) {
                    s_neg += 1.0 - hr / gr;
                    ++c_neg;
                }
            }
            if (c_pos > 0U && c_neg > 0U) {
                const double p0_pos = s_pos / static_cast<double>(c_pos);
                const double p0_neg = s_neg / static_cast<double>(c_neg);
                if (p0_pos > 0.0 && p0_pos < 1.0 && std::abs(p0_pos - p0_neg) < 1e-3) {
                    const double p0 = 0.5 * (p0_pos + p0_neg);
                    const double inv_v0 = 1.0 / (p0 * (1.0 - p0));
                    std::vector<double> w_tot(n_leaves_cur, 0.0);
                    std::vector<double> w_pos(n_leaves_cur, 0.0);
                    double w_sum = 0.0;
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::size_t r = row_of(t);
                        const std::size_t l = leaf_ids_cur[t];
                        const double wi = static_cast<double>(h[r]) * inv_v0;
                        w_sum += wi;
                        if (l < n_leaves_cur) {
                            w_tot[l] += wi;
                            if (g[r] < 0.0F) {
                                w_pos[l] += wi;
                            }
                        }
                    }
                    const double w_bar = w_sum / static_cast<double>(std::max<std::size_t>(n_root, 1U));
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::size_t r = row_of(t);
                        const std::size_t l = leaf_ids_cur[t];
                        const double wi = static_cast<double>(h[r]) * inv_v0;
                        if (l >= n_leaves_cur || w_tot[l] <= 0.0) {
                            gc_buf[r] = 0.0F;
                            hc_buf[r] = h[r];
                        } else if (w_pos[l] <= 0.0 || w_pos[l] >= w_tot[l]) {
                            const double pj = (w_pos[l] + 0.5 * w_bar) / (w_tot[l] + w_bar);
                            gc_buf[r] = 0.0F;
                            hc_buf[r] = static_cast<float>(wi * pj * (1.0 - pj));
                        } else {
                            const double pl = w_pos[l] / w_tot[l];
                            const double yi = (g[r] < 0.0F) ? 1.0 : 0.0;
                            gc_buf[r] = static_cast<float>(wi * (pl - yi));
                            hc_buf[r] = static_cast<float>(wi * pl * (1.0 - pl));
                        }
                    }
                    return;
                }
            }
        }
        std::vector<double> sg(n_leaves_cur, 0.0);
        std::vector<double> sh(n_leaves_cur, 0.0);
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::size_t r = row_of(t);
            const std::size_t l = leaf_ids_cur[t];
            if (l < n_leaves_cur) {
                sg[l] += static_cast<double>(g[r]);
                sh[l] += static_cast<double>(h[r]);
            }
        }
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::size_t r = row_of(t);
            const std::size_t l = leaf_ids_cur[t];
            const double mu_l = (l < n_leaves_cur && sh[l] > 1e-12) ? (sg[l] / sh[l]) : 0.0;
            gc_buf[r] = static_cast<float>(static_cast<double>(g[r]) -
                                           static_cast<double>(h[r]) * mu_l);
            hc_buf[r] = h[r];
        }
    };
    const std::size_t rf_pnum = ds.n_num_features();
    const std::size_t rf_pcat = sym.brd.paircat ? ds.n_cat_features() : 0U;
    const std::size_t rf_npairs =
        (rf_pnum >= 2U ? rf_pnum * (rf_pnum - 1U) / 2U : 0U) +
        rf_pcat * (rf_pnum + (rf_pcat >= 2U ? (rf_pcat - 1U) / 2U : 0U));
    const double rf_hp = exp_brd::harmonic_H(std::max<double>(static_cast<double>(rf_npairs), 1.0));
    bool have_obs = probe(0U, g, h);
    std::array<double, 3> u_obs = st->u;
    std::array<SymSplitChoice, 3> w_obs = st->win;
    for (std::size_t j = 0; j < cap && have_obs; ++j) {
        const int B = (j == 0U || exp_fast::cfg().rawb39) ? 39 : 19;
        const double eff_alpha = (exp_fast::cfg().rawj1 && j == 1U) ? 0.15 : raw_alpha;
        const std::size_t max_rank =
            static_cast<std::size_t>(std::floor(eff_alpha * static_cast<double>(B + 1)));
        std::copy_n(sym.leaf_ids.data(), n_root, ids.begin());
        // Positions grouped by parent (stable: position order within a parent).
        std::vector<std::uint32_t> order(n_root);
        for (std::size_t t = 0; t < n_root; ++t) {
            order[t] = static_cast<std::uint32_t>(t);
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](std::uint32_t a, std::uint32_t b) { return ids[a] < ids[b]; });
        std::vector<double> urow(static_cast<std::size_t>(B) + 1U, 0.0);
        urow[0] = std::max({u_obs[0], u_obs[1], u_obs[2]});
        std::size_t rank_so_far = 1U;
        std::vector<std::uint32_t> perm(n_root);
        // fit(groups=) / fit(time=): the level's projected null (group signs / era blocks, every
        // parent's G kept) replaces the within-parent permutations; the observed draw is unchanged.
        std::optional<exp_keyed::ProjectedNull> pn;
        if (kc.active) {
            pn.emplace(keyed_prepare(kc, gc, hc, ids.data(), n_root, rows, bagging));
            ++sym.keyed_raw_levels;
            sym.keyed_block = pn->block_length();
        }
        int b_done = 0;
        for (int b = 1; b <= B; ++b) {
            ++b_done;
            if (raw_fast) {
                st->raw_u0_target = (j >= 1U) ? urow[0] : -1.0;
                st->raw_skip_pair_null = (urow[0] > rf_hp + 18.0) && (j >= 1U || b > 5);
            }
            std::uint64_t s64 = seed ^ 0x9E3779B97F4A7C15ULL * 461228ULL ^
                                (0xBF58476D1CE4E5B9ULL * (j + 1U)) ^
                                (0x94D049BB133111EBULL * static_cast<std::uint64_t>(b));
            const auto next = [&s64]() {
                s64 += 0x9E3779B97F4A7C15ULL;
                std::uint64_t z = s64;
                z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31U);
            };
            if (pn) {
                keyed_draw(*pn, s64, hc, n_root, rows, bagging, gp.data(), hp.data());
                ++sym.keyed_raw_draws;
                if (probe(j, gp.data(), hp.data())) {
                    urow[static_cast<std::size_t>(b)] = std::max({st->u[0], st->u[1], st->u[2]});
                    if (urow[static_cast<std::size_t>(b)] >= urow[0]) {
                        ++rank_so_far;
                        if (raw_fast && j >= 1U && rank_so_far > max_rank) {
                            break;
                        }
                    }
                }
                continue;
            }
            perm = order;
            for (std::size_t a = 0; a < n_root;) {
                std::size_t e = a;
                while (e < n_root && ids[order[e]] == ids[order[a]]) {
                    ++e;
                }
                for (std::size_t i = e - a; i > 1U; --i) {
                    const auto k = static_cast<std::size_t>(next() % i);
                    std::swap(perm[a + i - 1U], perm[a + k]);
                }
                a = e;
            }
            // Position order[i] takes the gradient of position perm[i] (same parent).
            for (std::size_t i = 0; i < n_root; ++i) {
                const std::size_t to = row_of(order[i]);
                const std::size_t from = row_of(perm[i]);
                gp[to] = gc[from];
                hp[to] = hc[from];
            }
            if (probe(j, gp.data(), hp.data())) {
                urow[static_cast<std::size_t>(b)] = std::max({st->u[0], st->u[1], st->u[2]});
                if (urow[static_cast<std::size_t>(b)] >= urow[0]) {
                    ++rank_so_far;
                    if (raw_fast && j >= 1U && rank_so_far > max_rank) {
                        break;
                    }
                }
            }
        }
        st->raw_u0_target = -1.0;
        st->raw_skip_pair_null = false;
        int w = 0;
        for (int f = 1; f < 3; ++f) {
            if (u_obs[static_cast<std::size_t>(f)] > u_obs[static_cast<std::size_t>(w)]) {
                w = f;
            }
        }
        std::size_t rank = 0U;
        double mean_null = 0.0;
        for (std::size_t b = 0; b < urow.size(); ++b) {
            rank += (urow[b] >= urow[0]) ? 1U : 0U;
            mean_null += (b > 0U) ? urow[b] : 0.0;
        }
        mean_null /= static_cast<double>((raw_fast || raw_cent) ? std::max(b_done, 1) : B);
        const double E = 2.0 * std::max(0.0, urow[0] - mean_null);
        const SymSplitChoice& win = w_obs[static_cast<std::size_t>(w)];
        bool legal = false;
        have_obs = false;
        if (win.valid && j < 7U) {
            if (raw_cent) {
                st->forced[j] = win;
                st->ids_only = true;
                (void)probe(j + 1U, g, h);
                st->ids_only = false;
                next_ids.assign(sym.leaf_ids.data(), sym.leaf_ids.data() + n_root);
                legal = occupied(next_ids) > occupied(ids);
                if (legal) {
                    build_centered_gh(next_ids, std::size_t{1} << (j + 1U));
                    gc = gc_buf.data();
                    hc = hc_buf.data();
                    have_obs = probe(j + 1U, gc, hc);
                    u_obs = st->u;
                    w_obs = st->win;
                }
            } else {
                st->forced[j] = win;
                have_obs = probe(j + 1U, g, h);
                next_ids.assign(sym.leaf_ids.data(), sym.leaf_ids.data() + n_root);
                legal = occupied(next_ids) > occupied(ids);
                u_obs = st->u;
                w_obs = st->win;
            }
        }
        const bool ok = legal && E > 0.0 && static_cast<double>(rank) <= eff_alpha * (B + 1);
        // MITER_EXP_V41=rawlog: the interaction test of level j's split with the levels above it
        // (parents = the level's leaves, sides = its split), on the constant-start gradients.
        exp_v41::Inter itr;
        if (v41_log && j >= 1U && legal) { // legal implies a valid winner (win aliases w_obs)
            const std::size_t P = std::size_t{1} << j;
            if (is_bin) {
                std::vector<double> tab(P * 2U * 2U, 0.0);
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::size_t par = ids[t];
                    const std::size_t side = next_ids[t] & 1U;
                    const std::size_t yk = (g[row_of(t)] < 0.0F) ? 1U : 0U; // g = p0 - y
                    if (par < P) {
                        tab[(par * 2U + side) * 2U + yk] += 1.0;
                    }
                }
                itr = exp_v41::threeway(tab, P, 2U);
            } else {
                std::vector<double> c(P * 2U, 0.0);
                std::vector<double> s1(P * 2U, 0.0);
                std::vector<double> s2(P * 2U, 0.0);
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::size_t par = ids[t];
                    const std::size_t side = next_ids[t] & 1U;
                    const double yv = -static_cast<double>(g[row_of(t)]);
                    if (par < P) {
                        c[par * 2U + side] += 1.0;
                        s1[par * 2U + side] += yv;
                        s2[par * 2U + side] += yv * yv;
                    }
                }
                itr = exp_v41::gauss(c, s1, s2, P);
            }
        }
        const double V = is_bin ? std::min(sum_h, E) : -nd * std::expm1(-E / nd);
        const double df_h = exp_stat_hp::cfg().on ? exp_stat_hp::cfg().dfcost : 1.0;
        const double hz =
            std::ceil(std::log2(static_cast<double>(std::size_t{1} << j) +
                                V / (df_h * detm::log_det(nd))));
        Lv lv;
        lv.ok = ok && !v41_stopped;
        lv.after = v41_stopped;
        lv.win = w;
        lv.horizon = std::min(static_cast<double>(cap), std::max(static_cast<double>(j + 1U), hz));
        levels.push_back(lv);
        char buf[160];
        (void)std::snprintf(buf, sizeof buf,
                            " j%zu:u0=%.4g,E=%.4g,rank=%zu/%d,win=%d,legal=%d,ok=%d", j, urow[0], E,
                            rank, B + 1, w, legal ? 1 : 0, ok ? 1 : 0);
        log += buf;
        if (v41_log) {
            unsigned mx0 = 0U;
            unsigned mx1 = 0U;
            for (std::size_t t = 0; t < n_root; ++t) {
                mx0 = std::max<unsigned>(mx0, ids[t]);
                mx1 = std::max<unsigned>(mx1, (next_ids.size() == n_root) ? next_ids[t] : 0U);
            }
            char b2[128];
            (void)std::snprintf(b2, sizeof b2, ",iu=%.4g,idf=%.0f,ip=%zu,mx=%u/%u", itr.u, itr.df,
                                itr.parents, mx0, mx1);
            log += b2;
        }
        if (!ok) {
            if (!v41_log || !legal) {
                break;
            }
            v41_stopped = true;
        }
    }
    sym.raw_probe = false;
    sym.maxt_in_cal = saved_in_cal;
    sym.raw_state.reset();
    std::size_t m = 0U;
    std::size_t chain = 1U;
    for (std::size_t j = 0; j < levels.size(); ++j) {
        if (levels[j].ok && !levels[j].after) {
            ++m;
            chain = std::max(chain, j + 1U + ((levels[j].win == 2) ? 1U : 0U));
        }
    }
    chain = std::min(chain, cap);
    // MITER_EXP_BRD=rawmono (E1): one passed level never gives a shallower tree than none.
    // rawnores (E2): no reserve, k = chain (1 when nothing passes). rawmono2 (E3): E2 when nothing
    // passes, E1 when one level does.
    const std::size_t two = std::min<std::size_t>(2U, cap);
    std::size_t reserve = (m > 0U) ? chain : two; // RAW
    if (sym.brd.rawmono) {
        reserve = std::max(chain, two);
    } else if (sym.brd.rawnores) {
        reserve = chain;
    } else if (sym.brd.rawmono2) {
        reserve = (m == 0U) ? chain : std::max(chain, two);
    }
    const std::size_t k =
        (m < 2U) ? reserve : std::max(reserve, static_cast<std::size_t>(levels[0].horizon));
    char buf[96];
    (void)std::snprintf(buf, sizeof buf, " cap=%zu m=%zu chain=%zu k=%zu", cap, m, chain, k);
    sym.raw_log = log + buf;
    return k;
}

Tree grow_symmetric_tree(const Dataset& ds, const float* g, const float* h, const Params& params_in,
                         std::size_t tree_index, TreeWorkspace& ws, std::size_t n_root,
                         bool bagging, double* train_scores, const CtrGrowContext* ctr_ctx) {
    const std::size_t n = ds.n_rows();
    SymmetricWorkspace& sym = ws.sym;
    // MITER_EXP_B2: no level stop at gain <= min_gain_to_split (any valid split is taken; the
    // levels are pruned after growth).
    // SFLIP shadows grow with the normal min_gain (they must match MITER_EXP_MAXT alone), except
    // with MITER_EXP_B2=sf and MITER_EXP_A1=sf. Under B2=sf the fit's levels are scored against
    // tau_d at any gain, so the shadows must reach depth d under the same rule: with the normal
    // min_gain a shadow stopped at its first level of debiased gain <= 0, tau_d averaged only
    // the shadows still growing (biased up) and was 0 where none reached d (outside audit
    // 2026-12-07, Bug 3). A1-SF ranks every feasible family by its calibrated p-value, including
    // one whose best gain is <= min_gain_to_split (with MITER_EXP_UGAIN's debiased gain, a one-cut
    // feature's is <= 0 about 2/3 of the time under the null, so dropping those would bias the
    // choice against it however well it is calibrated); the shadows count them in their class's
    // null too. min_gain_to_split stays the level's existence test: the level is grown only if
    // some family's gain is above it (below, a1sf_level_gain), as before.
    std::optional<Params> b2_params;
    const bool no_min_gain =
        (sym.u2.b2 > 0 && (!sym.maxt_in_cal || sym.u2.b2 == 3)) || sym.u2.a1 == 3 || sym.brd.wy;
    // MITER_EXP_BRD=nominh: no hessian floor in the wy and MC_R6 trees either (V4 audit #6).
    const bool zero_minh = sym.mc_k > 1U || (sym.brd.nominh && (sym.brd.wy || sym.mcr6_tree));
    if (no_min_gain || zero_minh) {
        b2_params.emplace(params_in);
        if (no_min_gain) {
            b2_params->min_gain_to_split = -std::numeric_limits<double>::infinity();
        }
        if (zero_minh) {
            // MITER_EXP_MC=shex: no min_sum_hessian_in_leaf per (class, leaf) cell. A class
            // fitted out of a leaf (p ~ 0, H_k ~ 0) would fail it and block every split of the
            // level for all classes; zero-hessian sides still count as empty, and lambda keeps
            // the booster's class leaves finite (PORT_MC.md).
            b2_params->min_sum_hessian_in_leaf = 0.0;
        }
    }
    const Params& params = b2_params ? *b2_params : params_in;
    // MITER_EXP_BRD=raw (R6, notes/astra_fix_r6/SPEC_CPP.md "Scalar depth and boosting"): before
    // the fit's first tree, on its constant-prediction gradients, RELAY RAW picks one depth for
    // the fit. Level j < cap: the observed level scan and B = 39 (root) / 19 within-parent
    // permutations of (g, h) over the observed partition, each giving the family maxima U (axis /
    // categorical, oblique, pair); u = the row maximum, rank = #{b: u_b >= u_0} (inclusive), E =
    // 2 max(0, u_0 - mean_b u_b). The level passes iff the observed winner family's split grows
    // the occupied leaves, E > 0 and rank <= 0.05 (B + 1); the first failure stops. chain = max(1,
    // j + 1 + [pair] over passed j), no pass: min(2, cap); two or more: max(chain, horizon_0),
    // horizon_0 = min(cap, max(1, ceil(log2(1 + V / ln n)))), V = min(sum h, E) (binary) or -n
    // expm1(-E / n) (regression). cap = max(1, min(6, floor(log2(n / (2 ln max(2, p (n - 1))))))).
    if (sym.brd.wy && sym.brd.raw && sym.raw_task && sym.raw_depth == 0U && !sym.maxt_in_cal &&
        !sym.raw_probe && sym.mc_k == 1U) {
        sym.raw_depth = raw_select(ds, g, h, params_in, tree_index, ws, n_root, bagging, ctr_ctx);
        const exp_fable::Cfg& fb = exp_fable::cfg();
        if (fb.depth > 0) {
            sym.raw_depth = static_cast<std::size_t>(std::clamp(fb.depth, 1, 8));
        } else if (fb.dadd != 0) {
            sym.raw_depth = static_cast<std::size_t>(
                std::clamp(static_cast<int>(sym.raw_depth) + fb.dadd, 1, 8));
        }
    }
    // MITER_EXP_BRD=raw: a depth probe grows to its probed level; a fit tree (not a WY shadow)
    // grows the fit's RELAY RAW depth.
    std::size_t depth_limit = sym.max_depth;
    if (sym.raw_probe) {
        depth_limit = std::min(sym.max_depth, sym.raw_level + 1U);
    } else if ((sym.brd.raw || sym.mcr6_tree) && sym.raw_depth > 0U && !sym.maxt_in_cal) {
        // MITER_EXP_MCR6: the fit's depth D (A_FISHER_PROP or max_depth) for every MC_R6 tree.
        depth_limit = std::min(sym.max_depth, sym.raw_depth);
    }
    const std::uint32_t* rows = ws.row_indices.data();
    // MITER_EXP_MC=shex (core/exp_mc.hpp): mck stacked class copies of the rows; position
    // k n_per + i is row rows[k n_per + i] = i with class k's g and h. Positions map to rows
    // through `rows`, as under bagging, but g and h are already per position.
    const std::size_t mck = sym.mc_k;
    const std::size_t n_per = n_root / mck;
    // The most (class, leaf) cells of this tree's levels: the size of its per-leaf scratch.
    const std::size_t tree_cells = mck << depth_limit;
    const bool is_contiguous = !bagging && mck == 1U;

    // MITER_EXP_MAXT, SFLIP: before the fit's first tree, `reps` shadow growths of it on
    // sign-flipped gradients (same rows, features, oblique directions, CTR candidates, lambda and
    // min-data limits; nothing recorded in the model or the CTR state), giving tau_d.
    // MITER_EXP_A1=sf runs the same shadows (MAXT's reps) to calibrate its family classes.
    // MITER_EXP_SMALLH: one calibration per gradient stream (sym.maxt_stream, the class of a
    // per-class multiclass tree): the stream's own first tree calibrates it, instead of class 0's
    // first tree for every class (a rare class's null is not class 0's).
    // MITER_EXP_BRD=mccal: the same per-class streams without SMALLH (BRD v2.1 F5's per-class
    // calibration; the prototype's "per_class" mode).
    if ((sym.smallh || sym.brd.mccal) && !sym.maxt_in_cal && sym.maxt_stream != sym.maxt_loaded) {
        const std::size_t need = std::max(sym.maxt_stream, sym.maxt_loaded) + 1U;
        if (sym.maxt_streams.size() < need) {
            sym.maxt_streams.resize(need);
        }
        auto& out = sym.maxt_streams[sym.maxt_loaded];
        out.calibrated = sym.maxt_calibrated;
        out.tau = sym.maxt_tau;
        out.raw = sym.maxt_raw;
        out.nu = sym.maxt_nu;
        out.cnt = sym.maxt_cnt;
        out.a1sf = sym.a1sf_cal;
        out.last_cal = sym.maxt_last_cal;
        const auto& in = sym.maxt_streams[sym.maxt_stream];
        sym.maxt_calibrated = in.calibrated;
        sym.maxt_tau = in.tau;
        sym.maxt_raw = in.raw;
        sym.maxt_nu = in.nu;
        sym.maxt_cnt = in.cnt;
        sym.a1sf_cal = in.a1sf;
        sym.maxt_last_cal = in.last_cal;
        sym.maxt_loaded = sym.maxt_stream;
    }
    // recal=1 (exp/widediag): the null of the best gain depends on the current gradients (their
    // spread and tails), which change as the fit absorbs the signal; a bar from tree 0 only can sit
    // far above every later level (Internet-Ads: no level beat it after tree ~50). The shadows are
    // re-run at trees 1, 2, 4, 8, ... (a doubling schedule: O(log T) calibrations).
    // MITER_EXP_BRD=mccal: per class stream, on the stream's own round (sym.maxt_round).
    const std::size_t sched =
        (sym.maxt_round != static_cast<std::size_t>(-1)) ? sym.maxt_round : tree_index;
    if (sym.maxt.on && sym.maxt.recal && sym.maxt_calibrated && !sym.maxt_in_cal && sched > 0U &&
        (sched & (sched - 1U)) == 0U && sched != sym.maxt_last_cal) {
        sym.maxt_calibrated = false;
    }
    // MITER_EXP_BRD=wy (core/exp_brd.hpp): the stream's joint Westfall-Young bar, at its rounds
    // 0, 16, 64, 256, 1024, ...: kNPerm shadow growths on jointly permuted (g, h) (one global
    // permutation per shadow, a hash stream of its own) record the largest U per depth <= 2 over
    // the axis / categorical / CTR families and over the oblique winner (brd_sh_*). Replaces MAXT's
    // and A1-SF's SFLIP calibration while on.
    if (sym.brd.wy && !sym.maxt_in_cal) {
        if (sym.brd_streams.size() <= sym.maxt_stream) {
            sym.brd_streams.resize(sym.maxt_stream + 1U);
        }
        auto& st = sym.brd_streams[sym.maxt_stream];
        const std::size_t v16 = sched / 16U;
        const bool due =
            sched == 0U || (sched % 16U == 0U && v16 > 0U && (v16 & (v16 - 1U)) == 0U &&
                            (std::countr_zero(v16) % 2) == 0);
        if (!st.calibrated || (due && sched != st.last_round)) {
            exp_prof::ScopedTimer prof_wy(exp_prof::global().wy_shadows_ns);
            st.last_round = sched;
            sym.maxt_in_cal = true;
            std::array<std::vector<double>, 3> ac;
            std::array<std::vector<double>, 3> ob;
            double mac = 0.0;
            double mob = 0.0;
            // The shadows read (g, h) by row id (rows[t] under bagging), so the buffers hold all
            // n rows; under bagging only the bag's rows are permuted, among themselves (the
            // tree's own rows, as in the keyed null), and the out-of-bag rows stay 0 (unread).
            // Bug 2026-12-15: they were sized n_root (the bag) but written for all n rows.
            sym.brd_gperm.assign(std::max(n, n_root), 0.0F);
            sym.brd_hperm.assign(std::max(n, n_root), 0.0F);
            const std::size_t n_perm = bagging ? n_root : n; // rows permuted (shex: n_per = n)
            std::vector<std::uint32_t> perm(n_perm);
            const auto seed = static_cast<std::uint64_t>(params.random_state);
            // fit(groups=) / fit(time=): each shadow's (g, h) is a projected-null draw at the root
            // (one parent: the tree's rows; group signs / era blocks, G kept) instead of a global
            // row permutation.
            const KeyedCtx kc = keyed_ctx(ds, n_root, mck);
            std::optional<exp_keyed::ProjectedNull> pn;
            if (kc.active) {
                pn.emplace(keyed_prepare(kc, g, h, nullptr, n_root, rows, bagging));
                sym.brd_gperm.resize(std::max(n, n_root));
                sym.brd_hperm.resize(std::max(n, n_root));
                ++sym.keyed_wy_cals;
                sym.keyed_block = pn->block_length();
            }
            for (int r = 0; r < exp_brd::kNPerm; ++r) {
                std::uint64_t st64 = seed ^ (0x9E3779B97F4A7C15ULL * (sym.maxt_stream + 1U)) ^
                                     (0xBF58476D1CE4E5B9ULL * (sched + 1U)) ^
                                     (0x94D049BB133111EBULL * static_cast<std::uint64_t>(r + 1));
                const auto next = [&st64]() {
                    st64 += 0x9E3779B97F4A7C15ULL;
                    std::uint64_t z = st64;
                    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
                    return z ^ (z >> 31U);
                };
                if (!pn) {
                    for (std::size_t i = 0; i < n_perm; ++i) {
                        perm[i] = static_cast<std::uint32_t>(i);
                    }
                    for (std::size_t i = n_perm; i > 1U; --i) {
                        const auto j = static_cast<std::size_t>(next() % i);
                        std::swap(perm[i - 1U], perm[j]);
                    }
                }
                if (pn) {
                    keyed_draw(*pn, st64, h, n_root, rows, bagging, sym.brd_gperm.data(),
                               sym.brd_hperm.data());
                    ++sym.keyed_wy_draws;
                } else if (bagging) {
                    for (std::size_t i = 0; i < n_perm; ++i) {
                        sym.brd_gperm[rows[i]] = g[rows[perm[i]]];
                        sym.brd_hperm[rows[i]] = h[rows[perm[i]]];
                    }
                } else if (mck > 1U) {
                    // MITER_EXP_MC=shex: one permutation of the rows, the same for every class
                    // (a row's K gradients move together, as the joint null needs).
                    for (std::size_t k = 0; k < mck; ++k) {
                        const std::size_t o = k * n_per;
                        for (std::size_t i = 0; i < n_per; ++i) {
                            sym.brd_gperm[o + i] = g[o + perm[i]];
                            sym.brd_hperm[o + i] = h[o + perm[i]];
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        sym.brd_gperm[i] = g[perm[i]];
                        sym.brd_hperm[i] = h[perm[i]];
                    }
                }
                sym.brd_sh_ac.fill(0.0);
                sym.brd_sh_ob.fill(0.0);
                (void)grow_symmetric_tree(ds, sym.brd_gperm.data(), sym.brd_hperm.data(), params_in,
                                          tree_index, ws, n_root, bagging, nullptr, ctr_ctx);
                for (std::size_t d = 0; d < 3U; ++d) {
                    ac[d].push_back(sym.brd_sh_ac[d]);
                    ob[d].push_back(sym.brd_sh_ob[d]);
                }
                mac = sym.brd_sh_mac;
                mob = sym.brd_sh_mob;
            }
            sym.maxt_in_cal = false;
            for (std::size_t d = 0; d < 8U; ++d) {
                const std::size_t dd = std::min<std::size_t>(d, 2U);
                st.cal[d] = (d <= 2U) ? exp_brd::wy_calibrate(ac[dd], ob[dd], mac, mob) : st.cal[2];
            }
            st.calibrated = true;
            const char* cl = std::getenv("MITER_EXP_BRD_CAL_LOG"); // NOLINT(concurrency-mt-unsafe)
            if (cl != nullptr && *cl != '\0') {
                std::FILE* fh = std::fopen(cl, "a"); // NOLINT(cppcoreguidelines-owning-memory)
                if (fh != nullptr) {
                    (void)std::fprintf(fh, "brd_cal stream=%zu round=%zu m_ac=%g m_ob=%g",
                                       sym.maxt_stream, sched, mac, mob);
                    for (std::size_t d = 0; d < 3U; ++d) {
                        (void)std::fprintf(fh, " d%zu:u0=%.6g,meff=%.6g,cnull=%.6g,mobl=%.6g", d,
                                           st.cal[d].u0, st.cal[d].meff, st.cal[d].c_null,
                                           st.cal[d].m_obl_eff);
                    }
                    (void)std::fprintf(fh, "\n");
                    (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
                }
            }
        }
    }
    if ((sym.maxt.on || sym.u2.a1 == 3) && !sym.maxt_calibrated && !sym.maxt_in_cal &&
        !sym.brd.wy) {
        sym.maxt_last_cal = sched;
        const auto t0 = std::chrono::steady_clock::now();
        sym.maxt_in_cal = true;
        sym.maxt_gflip.resize(std::max(n, n_root));
        std::array<double, 8> sum_tau{};
        std::array<double, 8> sum_raw{};
        std::array<double, 8> sum_nu{};
        sym.maxt_cnt.fill(0);
        const auto seed = static_cast<std::uint64_t>(params.random_state);
        const std::uint32_t* sflip_unit = ds.has_groups() ? ds.row_groups().data() : nullptr;
        for (int r = 0; r < sym.maxt.reps; ++r) {
            if (mck > 1U) {
                // MITER_EXP_MC=shex: one sign per row, shared by the row's K class copies.
                for (std::size_t t = 0; t < n_root; ++t) {
                    sym.maxt_gflip[t] =
                        sflip_negative(seed, static_cast<std::uint64_t>(r), rows[t]) ? -g[t] : g[t];
                }
            } else if (sflip_unit != nullptr) {
                // fit(groups=): one sign per group, as the old gtkey MAXT.
                for (std::size_t i = 0; i < n; ++i) {
                    sym.maxt_gflip[i] =
                        sflip_negative(seed, static_cast<std::uint64_t>(r), sflip_unit[i]) ? -g[i]
                                                                                           : g[i];
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    sym.maxt_gflip[i] =
                        sflip_negative(seed, static_cast<std::uint64_t>(r), i) ? -g[i] : g[i];
                }
            }
            sym.maxt_raw.fill(std::numeric_limits<double>::quiet_NaN());
            (void)grow_symmetric_tree(ds, sym.maxt_gflip.data(), h, params_in, tree_index, ws,
                                      n_root, bagging, nullptr, ctr_ctx);
            for (std::size_t d = 0; d < sym.maxt_tau.size(); ++d) {
                if (!std::isnan(sym.maxt_raw[d])) {
                    sum_raw[d] += sym.maxt_raw[d];
                    sum_nu[d] += sym.maxt_nu[d];
                    sum_tau[d] += sym.maxt_tau[d];
                    ++sym.maxt_cnt[d];
                }
            }
        }
        for (std::size_t d = 0; d < sym.maxt_tau.size(); ++d) {
            const int c = sym.maxt_cnt[d];
            if (c == 0 && d > 0U) {
                // No shadow reached depth d (every leaf below 2 x min_data_in_leaf): the bar
                // carries over from depth d - 1 instead of dropping to 0 (no bar at all).
                sym.maxt_tau[d] = sym.maxt_tau[d - 1U];
                sym.maxt_raw[d] = sym.maxt_raw[d - 1U];
                sym.maxt_nu[d] = sym.maxt_nu[d - 1U];
                continue;
            }
            sym.maxt_tau[d] = (c > 0) ? sum_tau[d] / c : 0.0;
            sym.maxt_raw[d] = (c > 0) ? sum_raw[d] / c : 0.0;
            sym.maxt_nu[d] = (c > 0) ? sum_nu[d] / c : 0.0;
        }
        sym.maxt_in_cal = false;
        sym.maxt_calibrated = true;
        if (sym.u2.a1 == 3) {
            constexpr std::size_t kD = SymmetricWorkspace::kA1SfDepths;
            for (std::size_t c = 0; c < SymmetricWorkspace::kA1SfClasses; ++c) {
                std::array<exp_a1::SfCal, kD> fit{};
                for (std::size_t dd = 0; dd < kD; ++dd) {
                    fit[dd] = exp_a1::fit_sf(sym.a1sf_logv[c][dd], sym.a1sf_cens[c][dd]);
                    sym.a1sf_logv[c][dd].clear();
                    sym.a1sf_logv[c][dd].shrink_to_fit();
                }
                for (std::size_t dd = 0; dd < kD; ++dd) {
                    sym.a1sf_cal[c][dd] = exp_a1::SfCal{};
                    for (std::size_t off = 0; off < kD; ++off) {
                        if (off <= dd && fit[dd - off].on) {
                            sym.a1sf_cal[c][dd] = fit[dd - off];
                            break;
                        }
                        if (dd + off < kD && fit[dd + off].on) {
                            sym.a1sf_cal[c][dd] = fit[dd + off];
                            break;
                        }
                    }
                }
            }
            const char* a1_log = std::getenv("MITER_EXP_A1_LOG"); // NOLINT(concurrency-mt-unsafe)
            if (a1_log != nullptr && *a1_log != '\0') {
                // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
                std::FILE* fh = std::fopen(a1_log, "a");
                if (fh != nullptr) {
                    (void)std::fprintf(fh, "a1sf n_root=%zu reps=%d", n_root, sym.maxt.reps);
                    for (std::size_t c = 0; c < SymmetricWorkspace::kA1SfClasses; ++c) {
                        for (std::size_t dd = 0; dd < depth_limit; ++dd) {
                            const auto& cal = sym.a1sf_cal[c][dd];
                            if (cal.on) {
                                (void)std::fprintf(
                                    fh, " c%zu.d%zu:n=%g,cens=%g,beta=%.4g,theta=%.4g,lv0=%.4g", c,
                                    dd, cal.n_obs, cal.n_cens, cal.beta, std::exp(cal.log_theta),
                                    cal.log_v0);
                            }
                        }
                    }
                    (void)std::fprintf(fh, "\n");
                    (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
                }
            }
        }
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const char* log_path = std::getenv("MITER_EXP_MAXT_LOG"); // NOLINT(concurrency-mt-unsafe)
        if (sym.maxt.on && log_path != nullptr && *log_path != '\0') {
            // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
            std::FILE* fh = std::fopen(log_path, "a");
            if (fh != nullptr) {
                (void)std::fprintf(fh, "maxt n_root=%zu reps=%d kappa=%g floor=%d secs=%.6f",
                                   n_root, sym.maxt.reps, sym.maxt.kappa, sym.maxt.floor, secs);
                for (std::size_t d = 0; d < depth_limit; ++d) {
                    (void)std::fprintf(fh, " d%zu:tau=%.6g,raw=%.6g,nu=%.6g,cnt=%d", d,
                                       sym.maxt_tau[d], sym.maxt_raw[d], sym.maxt_nu[d],
                                       sym.maxt_cnt[d]);
                }
                (void)std::fprintf(fh, "\n");
                (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
            }
        }
    }
    const bool in_cal = sym.maxt_in_cal;
    if (!in_cal) {
        sym.brd_dev = -std::numeric_limits<double>::infinity(); // MITER_EXP_BRD=stop
        sym.brd_q = 0.0;
    }
    // B2-SF (MITER_EXP_B2=sf): MAXT's bar scores the levels for the prune instead of stopping
    // growth.
    // MITER_EXP_BRD=wy: its own acceptance replaces MAXT's stop, B2's prune and A1-SF.
    const bool wy = sym.brd.wy;
    const bool wy_fit = wy && !in_cal;
    const bool b2_sf = !in_cal && sym.u2.b2 == 3 && !wy;
    const bool maxt_stop = sym.maxt.on && !in_cal && !b2_sf && !wy;
    const bool psel = sym.maxt.psel;
    // MITER_EXP_A1 ranks the families like PSEL with its own penalty (it takes precedence).
    const int a1 = sym.u2.a1;
    const bool rank_fam = psel || a1 > 0;
    const int b2 = (in_cal || wy) ? 0 : sym.u2.b2;
    const bool need_nu = sym.maxt.on || psel || a1 == 1 || a1 == 3;
    // MITER_EXP_EBCAT=pen: the look-elsewhere count of an EB-shrunken partition is its cut
    // positions, min(C - 1, 2 max_cat_threshold) (the prefix scan from both ends).
    const bool ebcat_pen = sym.ebcat.on && sym.ebcat.pen;
    const auto ebcat_cuts = [&params](double n_cats) {
        return std::min(n_cats - 1.0,
                        2.0 * static_cast<double>(std::max(params.max_cat_threshold, 1)));
    };
    // A1-SF: shadows record the families' A1 statistics (their own ranking is plain A1); the fit's
    // trees use the recalibrated p-values.
    const bool a1sf_rec = a1 == 3 && in_cal && !wy;
    const bool a1sf_use = a1 == 3 && !in_cal && !wy;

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
    const bool honest =
        ws.honest_min_depth >= 0 && !(sym.maxt.on && sym.maxt.replace_h3) && !sym.brd.wy;
    const auto honest_from = static_cast<std::size_t>(honest ? ws.honest_min_depth : 0);
    const std::uint8_t* in_b = nullptr;
    if (honest) {
        sym.honest_g.resize(n_root);
        sym.honest_h.resize(n_root);
        sym.honest_b.resize(n_root);
        const auto seed = static_cast<std::uint64_t>(params.random_state);
        // fit(groups=): whole groups go to one half, so the half that estimates never shares a
        // group with the half that selects (time= keeps the row halves: an era is not a
        // replicate unit, and few eras would unbalance the halves).
        const std::uint32_t* unit = ds.has_groups() ? ds.row_groups().data() : nullptr;
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::uint64_t r = is_contiguous ? t : rows[t];
            const bool b = honest_in_b(seed, tree_index, (unit != nullptr) ? unit[r] : r);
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
    // MITER_EXP_UGAIN: g^2 of the rows the search sees (H3's half A when honest).
    const int ug_mode = sym.ucfg.mode;
    // Nobody reads Q in this tree (SymmetricWorkspace::ug_skip_q): with BRD phi the level's noise
    // is H phi (d0 = inf), so g^2, the Q histograms and the levels' Q sums are dead work. Set
    // after the shadow / probe growths above (they set their own).
    const bool ug_skip_q =
        ug_mode == 3 && sym.brd.phi && sym.brd_u_ratio > 0.0 && !sym.brd_reg &&
        !sym.brd.sparsebin && sym.u2.a1 != 2 &&
        (ds.n_cat_features() == 0U ||
         (sym.brd.catanova && sym.brd.wy && params.max_cat_to_onehot >= 2));
    sym.ug_skip_q = ug_skip_q;
    // MITER_EXP_FAST=axisfast: fuse regression Q (sum g^2) directly into HistBin::h on unweighted
    // regression fits so numeric & oblique histograms build in ONE 4-way grouped pass.
    const bool regq_active = exp_fast::cfg().axisfast && ug_mode > 0 && !ug_skip_q &&
                             sym.unit_h && sym.brd_reg && sym.sh_r == 0.0 &&
                             ds.n_num_features() > 1U;
    sym.regq_active = regq_active;
    sym.f32hist_active = exp_fast::cfg().f32hist && !sym.axis_hists_f32.empty() &&
                         std::isfinite(sym.brd_vref) && sym.brd_vref < 1e25;
    sym.obl_pool_ready = false;
    const bool need_qbuf = ug_mode > 0 && !ug_skip_q &&
                           (!regq_active || !exp_fast::cfg().oblpool || ds.n_cat_features() > 0U);
    if (need_qbuf) {
        sym.ug_qhist.resize(sym.ug_qhist_n);
        sym.ug_qprev.resize(sym.ug_qprev_n);
        sym.ug_qobl.resize(sym.ug_qobl_n);
        sym.ug_g2.resize(sym.ug_g2_n);
    }
    float* ug_g2 = nullptr;
    if (need_qbuf) {
        ug_g2 = sym.ug_g2.data();
        float gmax = 0.0F;
        for (std::size_t t = 0; t < n_root; ++t) {
            gmax = std::max(gmax, std::fabs(g_seq[t]));
        }
        // gmax = m 2^k2 with m in [0.5, 1): (g 2^-k2)^2 <= 1 neither overflows nor (for rows
        // within 2^60 of gmax) underflows float32, and a power-of-two scale does not change the
        // rounding of the square, so the sums are those of g^2 whenever g^2 itself fits.
        int k2 = 0;
        if (gmax > 0.0F && std::isfinite(gmax)) {
            (void)std::frexp(static_cast<double>(gmax), &k2);
        }
        sym.ug_g2_s = static_cast<float>(std::ldexp(1.0, -k2));
        sym.ug_g2_us = std::ldexp(1.0, 2 * k2);
        const float s2 = sym.ug_g2_s;
        for (std::size_t t = 0; t < n_root; ++t) {
            const float gs = g_seq[t] * s2;
            ug_g2[t] = gs * gs;
        }
    }

    // MITER_EXP_EBCAT: the tree's noise variance v = sum g^2 / sum h over the rows the search
    // sees (serial, in row order: the same at any thread count); -1 = off.
    double ebcat_v = -1.0;
    if (sym.ebcat.on && ds.n_cat_features() > 0U) {
        double sg2 = 0.0;
        double sh = 0.0;
        for (std::size_t t = 0; t < n_root; ++t) {
            const auto gv = static_cast<double>(g_seq[t]);
            sg2 += gv * gv;
            sh += static_cast<double>(h_seq[t]);
        }
        ebcat_v = (sh > 0.0 && std::isfinite(sg2 / sh)) ? sg2 / sh : 0.0;
    }
    sym.ebcat_v_cur = ebcat_v;

    LeafId* leaf_ids = sym.leaf_ids.data();
    std::memset(static_cast<void*>(leaf_ids), 0, n_root * sizeof(LeafId));

    LeafBuf<double> leaf_g(leaf_buf_n(tree_cells));
    LeafBuf<double> leaf_h(leaf_buf_n(tree_cells));
    LeafBuf<std::int32_t> leaf_c(leaf_buf_n(tree_cells));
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
        if (mck > 1U) {
            // MITER_EXP_MC=shex: class k's copies start in root leaf k (serial sums in position
            // order: thread-count independent).
            for (std::size_t k = 0; k < mck; ++k) {
                double gk = 0.0;
                double hk = 0.0;
                for (std::size_t t = k * n_per; t < (k + 1U) * n_per; ++t) {
                    gk += static_cast<double>(g_seq[t]);
                    hk += static_cast<double>(h_seq[t]);
                    leaf_ids[t] = static_cast<LeafId>(k);
                }
                leaf_g[k] = gk;
                leaf_h[k] = hk;
                leaf_c[k] = static_cast<std::int32_t>(n_per);
            }
        }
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
    LeafBuf<double> honest_gb(leaf_buf_n(tree_cells));
    LeafBuf<double> honest_hf(leaf_buf_n(tree_cells));
    auto honest_leaf_stats = [&](std::size_t n_lv) {
        std::fill_n(honest_gb.data(), n_lv, 0.0);
        std::fill_n(honest_hf.data(), n_lv, 0.0);
        for (std::size_t t = 0; t < n_root; ++t) {
            const LeafId l = leaf_ids[t];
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
        honest_leaf_stats(mck);
    }
    // MITER_EXP_UGAIN: Q = sum of g^2 per leaf of the current level.
    double* const leaf_q = sym.ug_leaf_q_buf.data();
    std::fill(sym.ug_leaf_q_buf.begin(), sym.ug_leaf_q_buf.end(), 0.0);
    auto ug_leaf_q_sums = [&](std::size_t n_lv) {
        std::fill(leaf_q, leaf_q + n_lv, 0.0);
        if (ug_g2 != nullptr) {
            for (std::size_t t = 0; t < n_root; ++t) {
                leaf_q[leaf_ids[t]] += static_cast<double>(ug_g2[t]) * sym.ug_g2_us;
            }
        } else {
            for (std::size_t t = 0; t < n_root; ++t) {
                const double gv = static_cast<double>(g_seq[t]);
                leaf_q[leaf_ids[t]] += gv * gv;
            }
        }
    };
    if (ug_mode > 0 && !ug_skip_q) {
        ug_leaf_q_sums(mck);
    }
    // MAXT / PSEL: the level's null scale nu = s^2 * rho over its n_lv leaves. s^2 = sum_l (Q_l -
    // G_l^2 / n_l) / sum_l H_l over the rows the search sees (Q = sum g^2), the gain units of a
    // signal-free split (1 for a calibrated log-loss); rho = mean over leaves of
    // (H_l / 2) / (H_l / 2 + lambda), the shrink of a typical child.
    // MITER_EXP_UGAIN=pq: the same scale from the level's one noise estimate, the hessian-weighted
    // mean of the leaves' posterior phi_l (sym.ug_phi), times rho.
    // MITER_EXP_SMALLH: each leaf's H is its secant information (weights and rho alike). The mean
    // of rho stays unweighted: the level's null gain is a sum over its leaves, each scaled by its
    // own shrink, so the plain mean is the right per-leaf scale once H~ no longer calls a leaf of
    // confidently wrong rows empty.
    const double sh_r = sym.sh_r;
    const double sh_hc = sym.sh_hcap; // SMALLH smoothness cap per row (sec_h)
    auto level_nu_pq = [&](std::size_t n_lv) {
        double num = 0.0;
        double den = 0.0;
        double rho = 0.0;
        double n_used = 0.0;
        for (std::size_t l = 0; l < n_lv; ++l) {
            if (leaf_c[l] > 0 && leaf_h[l] > 0.0) {
                const double hs = exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r,
                                                   static_cast<double>(leaf_c[l]) * sh_hc);
                num += hs * sym.ug_phi[l];
                den += hs;
                const double hh = 0.5 * hs;
                rho += (hh + params.lambda_l2 > 0.0) ? hh / (hh + params.lambda_l2) : 0.0;
                n_used += 1.0;
            }
        }
        if (!(den > 0.0) || !(n_used > 0.0)) {
            return 0.0;
        }
        return std::max(num, 0.0) / den * (rho / n_used);
    };
    auto level_nu = [&](std::size_t n_lv) {
        if (ug_mode == 3) {
            return level_nu_pq(n_lv);
        }
        LeafBuf<double> q(leaf_buf_n(n_lv));
        LeafBuf<double> cnt(leaf_buf_n(n_lv));
        for (std::size_t t = 0; t < n_root; ++t) {
            if (in_b != nullptr && in_b[t] != 0U) {
                continue;
            }
            const LeafId l = leaf_ids[t];
            const double gv = static_cast<double>(g_seq[t]);
            q[l] += gv * gv;
            cnt[l] += 1.0;
        }
        double num = 0.0;
        double den = 0.0;
        double rho = 0.0;
        double n_used = 0.0;
        for (std::size_t l = 0; l < n_lv; ++l) {
            if (cnt[l] > 0.0) {
                num += q[l] - (leaf_g[l] * leaf_g[l]) / cnt[l];
                den += leaf_h[l];
                const double hh = 0.5 * leaf_h[l];
                rho += (hh + params.lambda_l2 > 0.0) ? hh / (hh + params.lambda_l2) : 0.0;
                n_used += 1.0;
            }
        }
        if (!(den > 0.0) || !(n_used > 0.0)) {
            return 0.0;
        }
        return std::max(num, 0.0) / den * (rho / n_used);
    };

    const std::uint8_t* bins_base = ds.bins_col_major().data();
    const std::size_t p_num = ds.n_num_features();
    const std::int16_t* codes_base = (p_num > 0U) ? ds.codes_col_major().data() : nullptr;

    std::array<SymSplitChoice, 8> level_splits{};
    // MITER_EXP_B2: the levels it prunes leave no trace in the CTR state (outside audit
    // 2026-12-07, Bug 4). Their CTR splits are registered after the prune (kept levels only), and
    // cat_split_gain (the CTR combination partners' ranking for later trees) is rebuilt from the
    // kept levels; during growth it still sees every grown level, as before.
    const bool b2_defer_ctr = (sym.u2.b2 > 0 || sym.brd.wy) && !sym.maxt_in_cal &&
                              ctr_ctx != nullptr && ctr_ctx->state != nullptr &&
                              ctr_ctx->model != nullptr;
    std::vector<double> b2_cat_gain_before;
    if (b2_defer_ctr) {
        b2_cat_gain_before = ctr_ctx->state->cat_split_gain;
    }
    // MITER_EXP_B2: per kept level, its debiased gain and the chosen family's penalty.
    std::array<double, 8> b2_gain{};
    std::array<double, 8> b2_sf_score{};
    std::array<double, 8> b2_pen{};
    std::vector<CtrProjection> used_projs;
    const bool allow_ctr =
        (ctr_ctx != nullptr && ctr_ctx->state != nullptr && ctr_ctx->model != nullptr &&
         ctr_ctx->state->effective_max_complexity > 0 && ds.n_cat_features() > 0U);
    // Out-of-bag rows under bagging follow the CTR splits by their ordered CTR (see oob_ctr_bits).
    const bool ctr_oob = bagging && allow_ctr && train_scores != nullptr && !ws.oob_rows.empty();
    bool oob_ctr_used = false;
    std::size_t actual_depth = 0U;
    const double lam = params.lambda_l2;
    const double min_h = params.min_sum_hessian_in_leaf;
    const std::int32_t min_c = params.min_data_in_leaf;
    const double min_gain = params.min_gain_to_split;
    const int n_threads =
        std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));

    // MITER_EXP_BRD=wy / ebdq / bp: per level its net evidence dev_d, posterior q_d and the
    // variances of its main effect and of the interactions below it; the root's variance.
    std::array<double, 8> wy_dev{};
    // MITER_EXP_BRD_TREE_LOG only: per level 0 = no pair screen, 1 = screened, 2 = pair-seeded.
    if (!in_cal && !sym.raw_probe && tree_index == 0U) {
        sym.pair_miss_streak = 0U;
        sym.pair_skip_left = 0U;
        sym.obl_feat_gain.assign(ds.n_num_features(), 0.0);
        sym.obl_pool_valid_across = false;
    }
    bool pair_tried_this_tree = false;
    bool pair_hit_this_tree = false;
    const bool pair_skip_this_tree =
        exp_fast::cfg().pairgate && !in_cal && !sym.raw_probe && tree_index >= 3U &&
        sym.pair_skip_left > 0U;
    std::array<int, 8> wy_pairf{};
    std::array<double, 8> wy_q{};
    std::array<double, 8> wy_tm2{};
    std::array<double, 8> wy_ti2{};
    double wy_tau_root2 = 0.0;
    // MITER_EXP_BRD=shexbp (MITER_EXP_MC=shex, bp): each class's own variances and root variance,
    // and the posterior leaves of every (class, leaf) cell.
    const bool shexbp_fit = wy_fit && sym.brd.bp && sym.brd.shexbp && mck > 1U;
    std::vector<std::array<double, 8>> wy_tm2_k(shexbp_fit ? mck : 0U);
    std::vector<std::array<double, 8>> wy_ti2_k(shexbp_fit ? mck : 0U);
    std::vector<double> wy_tau_root2_k(shexbp_fit ? mck : 0U, 0.0);
    double wy_cum = 0.0;
    double wy_best_cum = -std::numeric_limits<double>::infinity();
    int wy_streak = 0;
    std::size_t wy_grown21 = 0U; // depth at which V21 alone would have stopped (0: not yet)
    const bool raw_fit = wy_fit && (sym.brd.raw || sym.mcr6_tree) && sym.raw_depth > 0U;
    // ebdq's K_hat (and its votes below) is read only by V21's lookahead stop and the no-evidence
    // keep, both replaced under raw_fit (no lookahead, keep = grown); raw_fit holds for every fit
    // tree of a fit once raw_depth is set (before the first fit tree), so the votes that would
    // feed K_hat are never read either.
    const std::size_t wy_khat =
        (wy_fit && sym.brd.ebdq && !raw_fit)
            ? (sym.brd.ebdqw ? exp_brd::ebdqw_khat(sym.brd_wsum.data(), sym.brd_wn,
                                                   exp_brd::kWcntAlphaStrict, true)
                             : exp_brd::ebdq_khat(sym.brd_votes))
            : 1U;
    for (std::size_t d = 0U; d < depth_limit; ++d) {
        if (n_root < 2U) {
            break;
        }
        const bool raw_ids_only =
            sym.raw_probe && static_cast<RawProbeState*>(sym.raw_state.get())->ids_only;
        if (raw_ids_only && d == sym.raw_level) {
            static_cast<RawProbeState*>(sym.raw_state.get())->reached = true;
            break;
        }
        // MITER_EXP_FAST=rawfast: fast-forward forced levels in raw_select probes without running
        // throwaway axis/cat/oblique/CTR searches!
        if ((exp_fast::cfg().rawfast || raw_ids_only) && sym.raw_probe && d < sym.raw_level) {
            const SymSplitChoice fc = static_cast<RawProbeState*>(sym.raw_state.get())->forced[d];
            if (!fc.valid) {
                break;
            }
            const std::size_t next_leaves = (mck << d) * 2U;
            if (fc.kind == NodeKind::Axis) {
                const std::uint8_t* col = bins_base + static_cast<std::size_t>(fc.axis.feature) * n;
                const auto& binner = ds.binner(fc.axis.feature);
                const std::uint8_t thr_bin = fc.axis.bin_idx;
                if (!binner.has_nan) {
                    advance_sym_leaves(fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                                       h_seq, leaf_g, leaf_h, leaf_c,
                                       [col, rows, is_contiguous, thr_bin](std::size_t t) noexcept {
                                           return col[is_contiguous ? t : rows[t]] <= thr_bin;
                                       });
                } else {
                    const std::uint8_t nan_bin = binner.nan_bin();
                    const bool nan_left = fc.axis.nan_go_left;
                    advance_sym_leaves(
                        fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                        leaf_g, leaf_h, leaf_c,
                        [col, rows, is_contiguous, thr_bin, nan_bin,
                         nan_left](std::size_t t) noexcept {
                            const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                            return (b == nan_bin) ? nan_left : (b <= thr_bin);
                        });
                }
            } else if (fc.kind == NodeKind::Categorical) {
                const std::uint8_t* col = bins_base + static_cast<std::size_t>(fc.cat.feature) * n;
                const CatBitset bs = fc.cat.left_bitset;
                advance_sym_leaves(fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                                   h_seq, leaf_g, leaf_h, leaf_c,
                                   [col, rows, is_contiguous, &bs](std::size_t t) noexcept {
                                       return cat_bitset_test(bs,
                                                              col[is_contiguous ? t : rows[t]]);
                                   });
            } else {
                const auto& ob = fc.oblique;
                if (ob.fine) {
                    const std::int32_t* fcp = ds.fine_codes();
                    const std::int32_t* f0 = fcp + static_cast<std::size_t>(ob.num_indices[0]) * n;
                    const std::int32_t* f1 = fcp + static_cast<std::size_t>(ob.num_indices[1]) * n;
                    const std::int32_t* f2 =
                        (ob.k == 3U) ? (fcp + static_cast<std::size_t>(ob.num_indices[2]) * n) : f0;
                    Node nd;
                    nd.oblique_k = ob.k;
                    nd.nan_go_left = ob.nan_go_left;
                    nd.oblique_fine = true;
                    nd.oblique_nan_fill = ob.nan_fill;
                    nd.oblique_threshold_i64 = ob.threshold;
                    for (std::uint8_t q = 0; q < ob.k; ++q) {
                        nd.oblique_weights[q] = ob.weights[q];
                        nd.oblique_fill[q] = ob.fill[q];
                    }
                    advance_sym_leaves(
                        fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                        leaf_g, leaf_h, leaf_c,
                        [f0, f1, f2, rows, is_contiguous, nd](std::size_t t) noexcept {
                            const std::size_t idx = is_contiguous ? t : rows[t];
                            const std::int32_t cs[3] = {f0[idx], f1[idx], f2[idx]};
                            return oblique_fine_goes_left(nd, cs);
                        });
                } else if (ob.k <= 3U) {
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
                    if (ob.nan_fill) {
                        Node nd;
                        nd.oblique_k = ob.k;
                        nd.nan_go_left = nan_left;
                        nd.threshold_i32 = thr;
                        for (std::uint8_t q = 0; q < ob.k; ++q) {
                            nd.oblique_weights[q] = ob.weights[q];
                            nd.oblique_fill[q] = ob.fill[q];
                        }
                        advance_sym_leaves(
                            fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                            leaf_g, leaf_h, leaf_c,
                            [c0, c1, c2, rows, is_contiguous, nd](std::size_t t) noexcept {
                                const std::size_t idx = is_contiguous ? t : rows[t];
                                const std::int16_t cs[3] = {c0[idx], c1[idx], c2[idx]};
                                return oblique_fill_goes_left(nd, cs);
                            });
                    } else {
                        advance_sym_leaves(
                            fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                            leaf_g, leaf_h, leaf_c,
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
                    }
                } else {
                    const std::int64_t thr = ob.threshold;
                    const bool nan_left = ob.nan_go_left;
                    advance_sym_leaves(
                        fc, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                        leaf_g, leaf_h, leaf_c,
                        [codes_base, n, rows, is_contiguous, &ob, thr,
                         nan_left](std::size_t t) noexcept {
                            const std::size_t idx = is_contiguous ? t : rows[t];
                            std::int64_t acc = 0;
                            for (std::uint8_t q = 0; q < ob.k; ++q) {
                                const std::int16_t x =
                                    codes_base[static_cast<std::size_t>(ob.num_indices[q]) * n +
                                               idx];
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
            if (d + 1U == sym.raw_level && ug_mode > 0 && !ug_skip_q && !raw_ids_only) {
                ug_leaf_q_sums(next_leaves);
            }
            continue;
        }
        struct RawSubGuard {
            bool& flag;
            bool saved;
            explicit RawSubGuard(bool& f, bool disable) : flag(f), saved(f) {
                if (disable) {
                    flag = false;
                }
            }
            ~RawSubGuard() { flag = saved; }
        } raw_sub_guard(sym.use_axis_sub,
                        exp_fast::cfg().rawfast && sym.raw_probe && d == sym.raw_level);
        if (wy) {
            sym.brd_lps.clear();
            sym.brd_lp_obl.clear();
        }
        const std::size_t n_leaves = mck << d; // MITER_EXP_MC=shex: (class, leaf) cells
        double total_h = 0.0;
        LeafBuf<double> parent_score(leaf_buf_n(n_leaves));
        for (std::size_t l = 0; l < n_leaves; ++l) {
            total_h += leaf_h[l];
            if (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0) {
                parent_score[l] = (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam);
            }
        }
        // MITER_EXP_UGAIN: the searches score children (G^2 - Q) / (H + lam) against these.
        const double* ug_lq = nullptr;
        // MITER_EXP_UGAIN=pq: the level's noise model (Smyth fit over its leaves, over the rows the
        // search sees), shared by every family's search, PSEL / MAXT's nu, B2 and EBCAT.
        sym_detail::UgNoise pq_lv;
        const sym_detail::UgNoise* pqp = nullptr;
        if (ug_mode == 3) {
            LeafBuf<double> cnt(leaf_buf_n(n_leaves));
            if (in_b != nullptr) {
                std::fill_n(cnt.data(), n_leaves, 0.0);
                for (std::size_t t = 0; t < n_root; ++t) {
                    cnt[leaf_ids[t]] += (in_b[t] != 0U) ? 0.0 : 1.0;
                }
            } else {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    cnt[l] = static_cast<double>(leaf_c[l]);
                }
            }
            if (sym.brd.phi && sym.brd_u_ratio > 0.0) {
                // MITER_EXP_BRD=phi (BRD v2.1 F2b): one empirical-Bayes phi for the level's
                // leaves (exp_noise::eb_var_phi), kappa = 2; no within-level spread (d0 = inf).
                const double ph = exp_noise::eb_var_phi(n_root, g_seq, h_seq, leaf_ids, in_b,
                                                        n_leaves, sym.brd_u_ratio, 2.0);
                std::fill(sym.ug_phi.begin(),
                          sym.ug_phi.begin() + static_cast<std::ptrdiff_t>(n_leaves), ph);
                sym.ug_d0 = std::numeric_limits<double>::infinity();
            } else if (sym.brd.ksmyth && sym.brd_reg) {
                // MITER_EXP_BRD=ksmyth (regression): kurtosis-adjusted log-scale Smyth EB.
                LeafBuf<exp_brd::KsLeaf> ks(leaf_buf_n(n_leaves));
                ks_leaf_sums(n_leaves, n_root, g_seq, h_seq, leaf_ids, in_b, ks);
                sym.ug_d0 = exp_brd::ksmyth_fit(n_leaves, ks, sym.ug_phi.data());
                if (sym.brd.pbox) {
                    // pbox: the level's kurtosis at the posterior phi (eval_cat_v21's k4_cat).
                    sym.brd_k4cat = exp_brd::pooled_kurtosis(n_leaves, ks, sym.ug_phi.data(),
                                                             1e-18 * sym.brd_vref);
                }
            } else {
                sym.ug_d0 = exp_noise::fit_level(n_leaves, cnt, leaf_g, leaf_h, leaf_q,
                                                 sym.ug_phi.data(), sh_r, sh_hc)
                                .d0;
            }
            if (sym.brd.pbox && sym.brd_reg && !sym.brd.ksmyth) {
                LeafBuf<exp_brd::KsLeaf> ks(leaf_buf_n(n_leaves));
                ks_leaf_sums(n_leaves, n_root, g_seq, h_seq, leaf_ids, in_b, ks);
                sym.brd_k4cat =
                    exp_brd::pooled_kurtosis(n_leaves, ks, sym.ug_phi.data(), 1e-18 * sym.brd_vref);
            }
            if (sym.brd.catbin && sh_r > 0.0 && ds.n_cat_features() > 0U) {
                // (brd_k4bin is read only by catanova's ANOVA of a categorical column.)
                // catbin (Bernoulli / softmax losses): the level's pooled kurtosis of the
                // standardized residuals, its sign kept (balanced labels are light-tailed:
                // kappa4 = 1 / p(1-p) - 6 < 0 at p = 1/2).
                LeafBuf<exp_brd::KsLeaf> ks(leaf_buf_n(n_leaves));
                ks_leaf_sums(n_leaves, n_root, g_seq, h_seq, leaf_ids, in_b, ks);
                sym.brd_k4bin =
                    exp_brd::pooled_kurtosis_signed(n_leaves, ks, sym.ug_phi.data(), 1e-18);
            }
            if (sym.brd.deff && wy && d >= 1U) {
                // MITER_EXP_BRD=deff: the level's phi times its design effect (levels d >= 1
                // only: not the root, not the root prior).
                const double de = deff_of_level(ds, sym.deff_part, n_root, mck, rows, is_contiguous,
                                                g_seq, h_seq, leaf_ids, in_b, n_leaves);
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    sym.ug_phi[l] *= de;
                }
            }
            if (sym.brd.welch) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    sym.ug_mu[l] = (leaf_h[l] > 0.0) ? leaf_g[l] / leaf_h[l] : 0.0;
                }
            }
            sym.ug_pq_active = true;
            pq_lv = sym_detail::ug_noise_of(sym);
            pqp = &pq_lv;
            if (wy_fit && d == 0U) {
                // BRD root variance: max(0, T_0 - phi_0) / H~_0 (T = the self-concordant 2LL).
                const double cap0 = static_cast<double>(leaf_c[0]) * sh_hc;
                const double t0 = exp_noise::sc_2ll(leaf_g[0], leaf_h[0], sh_r, cap0);
                const double h0 = exp_noise::sec_h(leaf_g[0], leaf_h[0], sh_r, cap0);
                wy_tau_root2 = std::max(0.0, t0 - sym.ug_phi[0]) / std::max(h0, 1e-12);
                for (std::size_t k = 0; k < wy_tau_root2_k.size(); ++k) {
                    // shexbp: class k's root cell k.
                    const double capk = static_cast<double>(leaf_c[k]) * sh_hc;
                    const double tk = exp_noise::sc_2ll(leaf_g[k], leaf_h[k], sh_r, capk);
                    const double hk = exp_noise::sec_h(leaf_g[k], leaf_h[k], sh_r, capk);
                    wy_tau_root2_k[k] = std::max(0.0, tk - sym.ug_phi[k]) / std::max(hk, 1e-12);
                }
            }
        }
        if (ug_mode > 0) {
            sym_detail::ugain_parent_scores(leaf_g, leaf_h, leaf_c, leaf_q, n_leaves, lam,
                                            parent_score, pqp);
            sym.ug_leaf_q = leaf_q;
            ug_lq = leaf_q;
        }

        SymSplitChoice choice;
        // MITER_EXP_BRD=catanova: the scan's best categorical (binary columns) and every ANOVA
        // column's partition with its ln p, for wy's pick.
        struct CatAv {
            CatSplitCandidate cand;
            double lp = 0.0;
        };
        CatSplitCandidate cat_plain;
        std::vector<CatAv> cat_avs;
        // A1-SF: the largest gain of any family this level (min_gain_to_split's test, see above).
        double a1sf_level_gain = -std::numeric_limits<double>::infinity();
        // PSEL: families are ranked by gain - pen_nu * pen(family); 0 when off (rank = gain).
        const double nu = need_nu ? level_nu(n_leaves) : 0.0;
        const double pen_nu = psel ? nu : 0.0;
        double best_score = -std::numeric_limits<double>::infinity();
        // A1: the null scale (PSEL's nu, or with "q" the null mean of a balanced cut from the Q
        // channel, Q_l (H_l / 2) / ((H_l / 2 + lam)(H_l + lam)) averaged over the leaves), the
        // number s of leaves that can be split and eps = min_data_in_leaf / rows per such leaf.
        double a1_nu = 0.0;
        double a1_s = 1.0; // a1_s_lv below: the level's (pbox scales it per categorical)
        double a1_eps = 0.45;
        double a1_rows = 1.0;     // rows the search sees per splittable leaf
        double a1_rows_all = 1.0; // ... summed over the splittable leaves
        double a1_ratio = 0.0;    // max (g - leaf mean)^2 / pooled within-leaf variance of g
        if (a1 > 0) {
            const double mc = std::max(static_cast<double>(min_c), 1.0);
            LeafBuf<double> cnt(leaf_buf_n(n_leaves));
            LeafBuf<double> q(leaf_buf_n(n_leaves));
            LeafBuf<double> gmin(leaf_buf_n(n_leaves));
            LeafBuf<double> gmax(leaf_buf_n(n_leaves));
            std::fill_n(gmin.data(), n_leaves, std::numeric_limits<double>::infinity());
            std::fill_n(gmax.data(), n_leaves, -std::numeric_limits<double>::infinity());
            for (std::size_t t = 0; t < n_root; ++t) {
                if (in_b != nullptr && in_b[t] != 0U) {
                    continue;
                }
                const LeafId l = leaf_ids[t];
                const auto gv = static_cast<double>(g_seq[t]);
                cnt[l] += 1.0;
                q[l] += gv * gv;
                gmin[l] = std::min(gmin[l], gv);
                gmax[l] = std::max(gmax[l], gv);
            }
            double n_split = 0.0;
            double rows_split = 0.0;
            double nu_q = 0.0;
            double n_q = 0.0;
            double ss = 0.0;
            double n_seen = 0.0;
            double dev2 = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (cnt[l] > 0.0) {
                    const double mean = leaf_g[l] / cnt[l];
                    ss += q[l] - leaf_g[l] * mean;
                    n_seen += cnt[l];
                    dev2 = std::max({dev2, (gmax[l] - mean) * (gmax[l] - mean),
                                     (gmin[l] - mean) * (gmin[l] - mean)});
                }
                if (cnt[l] >= 2.0 * mc) {
                    n_split += 1.0;
                    rows_split += cnt[l];
                }
                if (a1 == 2 && cnt[l] > 0.0) {
                    // Centred: Q - G^2 / n (the within-leaf spread, as PSEL's nu).
                    const double hh = 0.5 * leaf_h[l];
                    const double den = (hh + lam) * (leaf_h[l] + lam);
                    const double qc = std::max(leaf_q[l] - leaf_g[l] * leaf_g[l] / cnt[l], 0.0);
                    nu_q += (den > 0.0) ? qc * hh / den : 0.0;
                    n_q += 1.0;
                }
            }
            if (n_split > 0.0) {
                a1_s = n_split;
                a1_rows = rows_split / n_split;
                a1_rows_all = rows_split;
                a1_eps = mc / a1_rows;
            }
            a1_ratio = (ss > 0.0 && n_seen > 0.0) ? dev2 / (ss / n_seen) : 0.0;
            a1_nu = (a1 != 2) ? nu : ((n_q > 0.0) ? nu_q / n_q : 0.0);
        }
        // A1's family score is nu * (-2 ln p_adj) (exp_lookelsewhere.hpp); as a "penalty" it is
        // gain - score. With MITER_EXP_UGAIN the debiased gain is re-centred to the chi-square
        // scale (+ s: a fixed cut's null debias is about nu per splittable leaf).
        const double a1_shift = (ug_mode > 0) ? a1_s : 0.0;
        const double a1_s_lv = a1_s;
        // A one-side cut of m rows (summed over the s leaves) carries at most m * a1_ratio of the
        // statistic (bounded gradients), so the cuts that can reach c lie in [eps_c, 1 - eps_c].
        const auto a1_eps_at = [&](double c) {
            return (a1_ratio > 0.0) ? std::max(a1_eps, (c / a1_ratio) / a1_rows_all) : a1_eps;
        };
        // A1-SF: in a shadow, each call records the family's ln V in its class `cls` (every
        // candidate family is scored exactly once per level); in the fit's trees the class's
        // calibration maps p_adj to p_sf. The oblique and CTR winners (cls 4, 5) are not recorded
        // and use the axis-scan calibration (class 1) of the level: they are ordered scans as in
        // A1 and PSEL, and their search over directions / CTR candidates stays uncharged, so their
        // standing against the axis features is A1's (it carries the interaction lookahead, e.g.
        // parity; notes/full/A1SF_REPORT.md).
        const auto cal_cls = [](std::size_t cls) {
            return (cls < SymmetricWorkspace::kA1SfClasses) ? cls : std::size_t{1};
        };
        // MITER_EXP_BRD=pbox (regression): a categorical's statistic and degrees of freedom divided
        // by its Pitman-Box factor (exp_brd::pitman_box_va over the level's category counts); 1
        // for every other family. Set around the categorical calls (sequential).
        double pb_va = 1.0;
        const bool pbox_on = sym.brd.pbox && sym.brd_reg;
        const auto pbox_va_of = [&](std::uint32_t f) {
            if (!pbox_on || !(sym.brd_k4cat > 0.0)) {
                return 1.0;
            }
            double nc[256] = {};
            const std::uint8_t* col = ds.bins_col_major().data() + static_cast<std::size_t>(f) * n;
            for (std::size_t t = 0; t < n_root; ++t) {
                if (in_b != nullptr && in_b[t] != 0U) {
                    continue;
                }
                nc[col[is_contiguous ? t : rows[t]]] += 1.0;
            }
            return exp_brd::pitman_box_va(nc, 256U, sym.brd_k4cat);
        };
        const auto a1_pen = [&](exp_a1::Family fam, double k, double gain, std::size_t cls) {
            if (a1 == 3) {
                a1sf_level_gain = std::max(a1sf_level_gain, gain);
            }
            if (!(a1_nu > 0.0)) {
                return 0.0;
            }
            const double s_pb = a1_s_lv / pb_va;
            const double c = (gain / a1_nu + a1_shift) / pb_va;
            if (wy) {
                // MITER_EXP_BRD=wy: every candidate family's ln p_adj (Storey's list; a shadow's
                // maxima). cls 4 = the oblique winner (charged later, per level).
                const double cf0 = std::isfinite(c) ? c : ((c > 0.0) ? 1e300 : -1e300);
                const double c00 = std::max(cf0, 0.0);
                sym.brd_lps.push_back(exp_a1::log_p_adj(fam, c00, s_pb, a1_eps_at(c00), k));
                sym.brd_lp_obl.push_back(cls == 4U ? 1 : 0);
            }
            if (a1 != 3) {
                return gain - a1_nu * exp_a1::score(fam, c, s_pb, a1_eps_at(c), k);
            }
            const double cf = std::isfinite(c) ? c : ((c > 0.0) ? 1e300 : -1e300);
            const double c0 = std::max(cf, 0.0);
            const double lp = exp_a1::log_p_adj(fam, c0, s_pb, a1_eps_at(c0), k);
            if (a1sf_rec && cls < SymmetricWorkspace::kA1SfClasses) {
                const double lv = exp_a1::log_hazard(lp);
                if (std::isfinite(lv)) {
                    sym.a1sf_logv[cls][d].push_back(lv);
                } else {
                    sym.a1sf_cens[cls][d] += 1.0;
                }
            }
            const double lps = a1sf_use ? exp_a1::log_p_sf(lp, sym.a1sf_cal[cal_cls(cls)][d]) : lp;
            return gain - a1_nu * (-2.0 * lps + std::min(cf, 0.0));
        };
        // B2=pen with A1: the look-elsewhere part only, nu * 2 ln(p_adj / p_single) >= 0.
        const auto a1_le = [&](exp_a1::Family fam, double k, double gain, std::size_t cls) {
            if (!(a1_nu > 0.0)) {
                return 0.0;
            }
            const double c = std::max(gain / a1_nu + a1_shift, 0.0);
            double lp = exp_a1::log_p_adj(fam, c, a1_s, a1_eps_at(c), k);
            if (a1sf_use) {
                lp = exp_a1::log_p_sf(lp, sym.a1sf_cal[cal_cls(cls)][d]);
            }
            return a1_nu * 2.0 * std::max(lp - exp_a1::log_chi2_sf(a1_s, c), 0.0);
        };
        const auto fam_pen_ordered = [&](double k, double gain, std::size_t cls) {
            if (a1 > 0) {
                return a1_pen(exp_a1::Family::Scan, k, gain, cls);
            }
            return psel ? pen_nu * psel_pen_ordered(k, n_leaves) : 0.0;
        };
        // MITER_EXP_BRD=obl,oblkne: the oblique family's cut count is the distinct hybrid edges
        // the scan tried (AUDIT_W23 P-1), as an axis feature's a1_codes - 1; else kObliqueBins - 1
        // (63; the auditor's DEV run did not support the edge count: 52 +6.2 %).
        const bool oblkne = sym.brd.oblkne;
        const auto obl_k = [oblkne](const ObliqueSplitCandidate& c) {
            return (oblkne && c.n_cuts > 0U) ? static_cast<double>(c.n_cuts) : kObliqueBins - 1.0;
        };
        // A1-SF classes of an axis feature with k cutpoints and of a categorical with C categories.
        const auto axis_cls = [](double k) { return (k > 1.0) ? std::size_t{1} : std::size_t{0}; };
        const auto cat_onehot = [&](double n_cats) {
            return n_cats <= static_cast<double>(std::max(params.max_cat_to_onehot, 0));
        };
        const auto axis_pen = [&](std::uint32_t f, double gain) {
            // k = the cut positions between bins that hold rows (A1, and PSEL: the quantile
            // interpolation leaves empty bins on low-cardinality columns, which are no candidates;
            // audit 2026-12-07 LEAF #2).
            const double k = (a1 > 0 || psel)
                                 ? sym.a1_codes[f] - 1.0
                                 : static_cast<double>(ws.layout.num_regular_bins[f]) - 1.0;
            return fam_pen_ordered(k, gain, axis_cls(k));
        };
        const auto cat_pen = [&](std::uint32_t f, double gain) {
            if (a1 > 0) {
                const double n_cats = sym.a1_codes[f];
                const bool oh = cat_onehot(n_cats);
                pb_va = pbox_va_of(f);
                double pen = 0.0;
                if (ebcat_pen && !oh) {
                    // EB-shrunken partition: a cut-position scan; A1-SF keeps the grouped class.
                    pen = a1_pen(exp_a1::Family::Scan, ebcat_cuts(n_cats), gain, std::size_t{3});
                } else {
                    pen = a1_pen(oh ? exp_a1::Family::OneHot : exp_a1::Family::Grouped, n_cats,
                                 gain, oh ? std::size_t{2} : std::size_t{3});
                }
                pb_va = 1.0;
                return pen;
            }
            if (!psel) {
                return 0.0;
            }
            // The categories that hold training rows: C real levels (+ OTHER / MISSING only when
            // rows map there), as meff_sim calibrated the tables and the scan counts n_used. The
            // encoder's code range is C + 2, which charged a yes/no column as a 4-way family
            // (audit 2026-12-07 LEAF #1).
            const auto n_cats = static_cast<std::size_t>(sym.a1_codes[f]);
            if (ebcat_pen &&
                n_cats > static_cast<std::size_t>(std::max(params.max_cat_to_onehot, 0))) {
                // MITER_EXP_EBCAT=pen: an EB-shrunken partition only chose a cut position.
                return pen_nu * psel_pen_ordered(ebcat_cuts(static_cast<double>(n_cats)), n_leaves);
            }
            return pen_nu * psel_pen_cat(n_cats, params.max_cat_to_onehot, n_leaves);
        };
        const auto& active_num = ws.layout.active_num_features;
        const std::size_t n_num_act = active_num.size();
        const auto& active_cat = ws.layout.active_cat_features;
        const std::size_t n_cat_act = active_cat.size();
        LeafBuf<std::uint8_t> small_bit(leaf_buf_n(n_leaves));
        std::size_t n_small = 0U;
        if (d >= 1U && sym.use_axis_sub && (n_num_act + n_cat_act > 0U)) {
            n_small = collect_small_pair_rows(leaf_ids, rows, n_root, is_contiguous, g_seq, h_seq,
                                              leaf_c, n_leaves, n_threads, sym, small_bit);
        }
        // MITER_EXP_UGAIN: feature f's Q histogram into qh. With histogram subtraction (d >= 1)
        // only the small children are summed and each large child = parent - small, as for G and
        // H; the level is kept in ug_qprev for the next one.
        const auto ug_build_q = [&](std::uint32_t f, const std::uint8_t* col, std::size_t stride,
                                    HistBin* qh) noexcept {
            HistBin* qprev =
                sym.use_axis_sub
                    ? (sym.ug_qprev.data() + sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                    : nullptr;
            const std::size_t n_pairs = n_leaves / 2U;
            if (qprev != nullptr && d >= 1U) {
                sym_detail::ugain_build_qhist_small(
                    col, sym.small_rows.data(), sym.small_pairs.data(), sym.small_g.data(), n_small,
                    n_pairs, stride, qh, sym.ug_g2_s, sym.ug_g2_us);
                sym_detail::reconstruct_sym_hist_from_small(qh, qprev, small_bit, n_pairs, stride,
                                                            leaf_c);
            } else {
                sym_detail::ugain_build_qhist(col, rows, n_root, is_contiguous, leaf_ids, ug_g2,
                                              n_leaves, stride, qh, sym.ug_g2_us);
            }
            if (qprev != nullptr && d + 1U < depth_limit) {
                std::memcpy(static_cast<void*>(qprev), static_cast<const void*>(qh),
                            n_leaves * stride * sizeof(HistBin));
            }
        };

        // MITER_EXP_BRD=sparsebin: the exact sandwich histogram of a categorical column with few
        // bins (after ug_build_q, which keeps .h out of its subtraction state).
        const auto snd_build_q = [&](const std::uint8_t* col, std::size_t stride,
                                     HistBin* qh) noexcept {
            if (pqp != nullptr && pqp->snd_bin && stride <= sym_detail::kSndMaxBins) {
                sym_detail::snd_build_qhist(col, rows, n_root, is_contiguous, leaf_ids, g_seq,
                                            h_seq, leaf_g, leaf_h, n_leaves, stride, qh);
            }
        };

        // 1. Axis-aligned numeric splits (bundled features first: one pass per bundle).
        const bool prof_axis_on = exp_prof::enabled() && !sym.maxt_in_cal;
        const auto prof_axis_t0 = prof_axis_on ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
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
        double axis_score = choice.axis.gain;
        if (a1 > 0 && choice.axis.valid) {
            // An EFB-bundled winner: on A1's score scale too.
            axis_score -= axis_pen(choice.axis.feature, choice.axis.gain);
        }
        // MITER_EXP_FABLE sn: noise on the split score in null units. Every candidate column
        // (key = its feature index; the oblique and the CTR family have one key each) owns one
        // N(0, 1) draw xi per tree and level. Within a family the columns compete on
        // (sqrt(score / nu) + dose xi)^2, score = nu (-2 ln p_adj); the family winners compete on
        // the expected risk reduction read at the gain moved the same way (fable_gain). The
        // winner keeps its real gain, ln p and evidence everywhere downstream. Off in the
        // calibration shadows.
        const double fable_sn = sym.maxt_in_cal ? 0.0 : sym.fable_sn;
        const double fable_unit =
            (a1_nu > 0.0) ? a1_nu : ((sym.brd_u_ratio > 0.0) ? sym.brd_u_ratio : 1.0);
        const auto fable_xi = [&](std::uint64_t key) {
            CounterRng r(params.random_state, static_cast<std::uint64_t>(tree_index),
                         static_cast<std::uint64_t>(d), key, 78U);
            return r.next_normal();
        };
        const auto fable_sc = [&](double sc, std::uint32_t f) {
            if (!(fable_sn > 0.0)) {
                return sc;
            }
            const double z = std::sqrt(std::max(sc, 0.0) / fable_unit) + fable_sn * fable_xi(f);
            return z * std::abs(z) * fable_unit;
        };
        const auto fable_gain = [&](double gain, std::uint64_t key) {
            if (!(fable_sn > 0.0)) {
                return gain;
            }
            const double z = std::sqrt(std::max(gain / fable_unit + a1_shift, 0.0)) +
                             fable_sn * fable_xi(key);
            return (z * std::abs(z) - a1_shift) * fable_unit;
        };
        if (fable_sn > 0.0 && choice.axis.valid) {
            axis_score = fable_sc(axis_score, choice.axis.feature);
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
                HistBin* qh_f = nullptr;
                if (ug_mode > 0 && !ug_skip_q) {
                    qh_f = sym.ug_qhist.data();
                    ug_build_q(f, col, stride, qh_f);
                }
                const AxisSplitCandidate c = scan_sym_axis_feature(
                    ds, f, nb, has_nan, n_leaves, hist_f, leaf_g, leaf_h, leaf_c, parent_score,
                    total_h, lam, min_h, min_c, min_gain, params, tree_index, static_cast<int>(d),
                    (rank_fam || fable_sn > 0.0) ? -std::numeric_limits<double>::infinity()
                                                 : choice.axis.gain,
                    qh_f, ug_lq, pqp);
                if (c.valid) {
                    const double sc = fable_sc(c.gain - axis_pen(f, c.gain), f);
                    if (sc > axis_score) {
                        choice.axis = c;
                        axis_score = sc;
                    }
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
            const bool axis_direct_f32 =
                exp_fast::cfg().light && sym.f32hist_active && !sym.q_int &&
                !sym.axis_hists_f32.empty() && (!sym.unit_h || regq_active) &&
                (regq_active || (ug_mode > 0 && ug_skip_q && pqp != nullptr && !pqp->welch &&
                                 pqp->q_raw_h && pqp->phi != nullptr && pqp->sh_r > 0.0));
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
                const bool use_direct = axis_direct_f32 && !is_efb(active_num[i0]);
                if (is_efb(active_num[i0])) {
                    expand_efb_member(sym, active_num[i0], strides[0], n_leaves, leaf_g, leaf_h,
                                      leaf_c, hist_fs[0]);
                } else {
                    build_sym_feature_hist_group(
                        len, cols, strides, hist_fs, prev_fs, rows, n_root, is_contiguous, leaf_ids,
                        g_seq, h_seq, d, depth_limit, n_leaves, n_small, small_bit, sym, leaf_c,
                        regq_active, use_direct);
                }
                for (std::size_t gi = 0; gi < len; ++gi) {
                    const std::uint32_t f = active_num[i0 + gi];
                    HistBin* qh_f = nullptr;
                    if (ug_mode > 0 && !ug_skip_q && !regq_active) {
                        qh_f = sym.ug_qhist.data() + (bufs - sym.axis_multi_hists.data()) +
                               gi * hist_cap;
                        ug_build_q(f, cols[gi], strides[gi], qh_f);
                    }
                    const AxisSplitCandidate c =
                        use_direct
                            ? scan_sym_axis_feature_f32(
                                  ds, f, ws.layout.num_regular_bins[f],
                                  ws.layout.has_nan[f] != 0U, n_leaves,
                                  sym.axis_hists_f32.data() +
                                      (hist_fs[gi] - sym.axis_multi_hists.data()),
                                  leaf_g, leaf_h, leaf_c, parent_score, total_h, lam, min_h, min_c,
                                  min_gain, params, tree_index, static_cast<int>(d), floor_gain,
                                  ug_lq, pqp, regq_active)
                            : scan_sym_axis_feature(
                                  ds, f, ws.layout.num_regular_bins[f],
                                  ws.layout.has_nan[f] != 0U, n_leaves, hist_fs[gi], leaf_g, leaf_h,
                                  leaf_c, parent_score, total_h, lam, min_h, min_c, min_gain,
                                  params, tree_index, static_cast<int>(d), floor_gain, qh_f, ug_lq,
                                  pqp, regq_active);
                    cand_res[i0 + gi] = c;
                    if (!par && !rank_fam && !(fable_sn > 0.0) && c.valid && c.gain > floor_gain) {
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
            if (exp_fast::cfg().light && wy && (in_cal || (sym.raw_probe && d == sym.raw_level)) &&
                a1 > 0 && a1 != 3 && !(fable_sn > 0.0)) {
                // Exact pruning: -log_p_adj(Scan, c, s, eps(c), k) is strictly monotone in gain
                // for fixed k, and wy_shadows / raw_select only need max(-lp) over axis features.
                std::array<std::int64_t, 256> best_idx;
                best_idx.fill(-1);
                for (std::size_t idx = 0U; idx < cand_res.size(); ++idx) {
                    const AxisSplitCandidate& c = cand_res[idx];
                    if (!c.valid) {
                        continue;
                    }
                    const auto kd = sym.a1_codes[c.feature] - 1.0;
                    const std::int64_t ki =
                        (kd >= 0.0 && kd < 256.0 && std::floor(kd) == kd)
                            ? static_cast<std::int64_t>(kd)
                            : -1;
                    if (ki < 0) {
                        const double sc = c.gain - axis_pen(c.feature, c.gain);
                        if (sc > axis_score) {
                            choice.axis = c;
                            axis_score = sc;
                        }
                        continue;
                    }
                    const auto ku = static_cast<std::size_t>(ki);
                    if (best_idx[ku] < 0 || c.gain > cand_res[static_cast<std::size_t>(best_idx[ku])].gain) {
                        best_idx[ku] = static_cast<std::int64_t>(idx);
                    }
                }
                for (std::size_t ku = 0U; ku < 256U; ++ku) {
                    if (best_idx[ku] >= 0) {
                        const AxisSplitCandidate& c =
                            cand_res[static_cast<std::size_t>(best_idx[ku])];
                        const double sc = c.gain - axis_pen(c.feature, c.gain);
                        if (sc > axis_score) {
                            choice.axis = c;
                            axis_score = sc;
                        }
                    }
                }
            } else {
                for (const AxisSplitCandidate& c : cand_res) {
                    if (c.valid) {
                        const double sc = fable_sc(c.gain - axis_pen(c.feature, c.gain), c.feature);
                        if (sc > axis_score) {
                            choice.axis = c;
                            axis_score = sc;
                        }
                    }
                }
            }
        }
        if (fable_sn > 0.0 && choice.axis.valid) {
            axis_score = choice.axis.gain - axis_pen(choice.axis.feature, choice.axis.gain);
        }
        if (n_num_act > 0U) {
            if (choice.axis.valid) {
                choice.kind = NodeKind::Axis;
                choice.gain = choice.axis.gain;
                choice.valid = true;
                best_score = axis_score;
            }
        }

        if (prof_axis_on) {
            exp_prof::global().axis_ns.fetch_add(
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - prof_axis_t0)
                                               .count()),
                std::memory_order_relaxed);
        }
        // 2. Categorical K1 splits.
        // MITER_EXP_BRD=catanova: a column with >= 3 categories (sym.a1_codes: the categories that
        // hold training rows; by column type, as the prototype's cat_multi_cols) gets the
        // prototype's ANOVA-EB (exp_cat::cat_anova) on its level histogram instead of the scan.
        // The engine's units: Var(g) = phi_l h (ug_phi), so u = h; the cap L = rows x sh_hcap.
        const bool cat_av_on = sym.brd.catanova && wy && pqp != nullptr;
        const auto cat_is_av = [&](std::uint32_t f) {
            return cat_av_on && f < sym.a1_codes.size() && sym.a1_codes[f] >= 3.0;
        };
        const auto cat_av_eval = [&](std::uint32_t f, std::uint16_t nb, const HistBin* fh,
                                     CatSplitCandidate& cand) {
            const std::size_t m = n_leaves * nb;
            const bool cf = exp_fast::cfg().catfast;
            thread_local std::vector<double> tls_hg, tls_hh, tls_hl;
            thread_local std::vector<std::int32_t> tls_hc;
            thread_local std::vector<std::int64_t> tls_tc;
            std::vector<double> loc_hg, loc_hh, loc_hl;
            std::vector<std::int32_t> loc_hc;
            std::vector<std::int64_t> loc_tc;
            auto& hg = cf ? tls_hg : loc_hg;
            auto& hh = cf ? tls_hh : loc_hh;
            auto& hl = cf ? tls_hl : loc_hl;
            auto& hc = cf ? tls_hc : loc_hc;
            auto& tc = cf ? tls_tc : loc_tc;
            hg.resize(m);
            hh.resize(m);
            hl.resize(m);
            hc.resize(m);
            tc.assign(nb, 0);
            if (cf) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    const std::size_t off = l * nb;
                    if (leaf_c[l] <= 0) {
                        std::fill_n(hg.data() + off, nb, 0.0);
                        std::fill_n(hh.data() + off, nb, 0.0);
                        std::fill_n(hl.data() + off, nb, 0.0);
                        std::fill_n(hc.data() + off, nb, 0);
                        continue;
                    }
                    for (std::size_t b = 0; b < nb; ++b) {
                        const std::size_t i = off + b;
                        hg[i] = fh[i].g;
                        hh[i] = fh[i].h;
                        hc[i] = fh[i].c;
                        hl[i] = static_cast<double>(fh[i].c) * sh_hc;
                        tc[b] += fh[i].c;
                    }
                }
            } else {
                for (std::size_t i = 0; i < m; ++i) {
                    if (leaf_c[i / nb] <= 0) {
                        hg[i] = hh[i] = hl[i] = 0.0;
                        hc[i] = 0;
                        continue;
                    }
                    hg[i] = fh[i].g;
                    hh[i] = fh[i].h;
                    hc[i] = fh[i].c;
                    hl[i] = static_cast<double>(fh[i].c) * sh_hc;
                    tc[i % nb] += fh[i].c;
                }
            }
            LeafBuf<double> ll(leaf_buf_n(n_leaves));
            for (std::size_t l = 0; l < n_leaves; ++l) {
                ll[l] = static_cast<double>(leaf_c[l]) * sh_hc;
            }
            exp_cat::AnovaIn in;
            in.vref = sym.brd_vref; // #57: y-scale floors
            in.n_leaves = n_leaves;
            in.nb = nb;
            in.hg = hg.data();
            in.hh = hh.data();
            in.hu = hh.data();
            in.hL = hl.data();
            in.hc = hc.data();
            in.leaf_g = leaf_g;
            in.leaf_h = leaf_h;
            in.leaf_u = leaf_h;
            in.leaf_L = ll;
            in.leaf_c = leaf_c;
            in.phi = sym.ug_phi.data();
            in.R = sh_r;
            in.min_c = std::max<std::int32_t>(min_c, 1);
            in.use_svd = !in_cal; // the prototype's shadows order by alpha only
            in.score = sym.brd.catbin && sh_r > 0.0;
            in.kappa4 =
                in.score ? sym.brd_k4bin : ((sym.brd.pbox && sym.brd_reg) ? sym.brd_k4cat : 0.0);
            in.eff_df = sym.brd.catdf;
            in.pool_df = sym.brd.catpool;
            in.comb = sym.brd.catcomb;
            in.f8 = sym.brd.f8;
            in.lim = params.max_cat_threshold;
            exp_cat::AnovaOut o = cf ? exp_cat::cat_anova_clean(in) : exp_cat::cat_anova(in);
            cand = CatSplitCandidate{};
            if (!o.none && !o.gated) {
                cand.feature = f;
                cand.gain = o.T;
                cand.default_go_left = (o.h_left >= (total_h - o.h_left));
                for (std::size_t b = 0; b < nb; ++b) {
                    if (o.left[b] != 0U || (tc[b] <= 0 && cand.default_go_left)) {
                        cat_bitset_set(cand.left_bitset, static_cast<std::uint8_t>(b));
                    }
                }
                cand.valid = true;
            }
            return o;
        };
        std::vector<exp_cat::AnovaOut> av_res(cat_av_on ? n_cat_act : 0U);
        std::vector<CatSplitCandidate> av_cand(cat_av_on ? n_cat_act : 0U);
        if (n_cat_act > 0U) {
            double cat_score = choice.cat.gain;
            double fable_cat_real = cat_score; // sn: the winner's score without the noise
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
                    if (cat_is_av(f)) {
                        av_res[idx] = cat_av_eval(f, nb, hist_f, av_cand[idx]);
                        continue;
                    }
                    HistBin* qh_f = nullptr;
                    if (ug_mode > 0 && !ug_skip_q) {
                        qh_f = sym.ug_qhist.data() + tid * 4U * sym.max_level_leaves * 256U;
                        ug_build_q(f, col, nb, qh_f);
                        snd_build_q(col, nb, qh_f);
                    }
                    cand_res[idx] = scan_sym_cat_feature(
                        f, nb, n_leaves, hist_f, leaf_g, leaf_h, leaf_c, total_h, lam, min_h, min_c,
                        min_gain, params, qh_f, ug_lq, ebcat_v, pqp, sym.ebcat.smooth, mck);
                }
                for (const CatSplitCandidate& c : cand_res) {
                    if (c.valid) {
                        const double sc_r = c.gain - cat_pen(c.feature, c.gain);
                        const double sc = fable_sc(sc_r, c.feature);
                        if (sc > cat_score) {
                            choice.cat = c;
                            cat_score = sc;
                            fable_cat_real = sc_r;
                        }
                    }
                }
            } else if (exp_fast::cfg().catfast && n_cat_act > 1U) {
                // 4-way grouped categorical histogram build (one row sweep per 4 cat columns).
                constexpr std::size_t kCatGrp = 4U;
                const std::size_t hist_cap = sym.max_level_leaves * 256U;
                for (std::size_t i0 = 0; i0 < n_cat_act; i0 += kCatGrp) {
                    const std::size_t len = std::min(kCatGrp, n_cat_act - i0);
                    const std::uint8_t* cols[kCatGrp] = {};
                    std::size_t strides[kCatGrp] = {};
                    HistBin* hist_fs[kCatGrp] = {};
                    HistBin* prev_fs[kCatGrp] = {};
                    for (std::size_t gi = 0; gi < len; ++gi) {
                        const std::uint32_t f = active_cat[i0 + gi];
                        strides[gi] = ws.layout.num_regular_bins[f];
                        cols[gi] = bins_base + static_cast<std::size_t>(f) * n;
                        hist_fs[gi] = sym.axis_multi_hists.data() + gi * hist_cap;
                        prev_fs[gi] = sym.use_axis_sub
                                          ? (sym.prev_axis_hists.data() +
                                             sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                          : nullptr;
                    }
                    {
                        exp_prof::ScopedTimer prof_ch(exp_prof::global().cat_hist_ns);
                        build_sym_feature_hist_group(len, cols, strides, hist_fs, prev_fs, rows,
                                                     n_root, is_contiguous, leaf_ids, g_seq, h_seq,
                                                     d, depth_limit, n_leaves, n_small, small_bit,
                                                     sym, leaf_c, false);
                    }
                    for (std::size_t gi = 0; gi < len; ++gi) {
                        const std::size_t idx = i0 + gi;
                        const std::uint32_t f = active_cat[idx];
                        const auto nb = static_cast<std::uint16_t>(strides[gi]);
                        if (cat_is_av(f)) {
                            av_res[idx] = cat_av_eval(f, nb, hist_fs[gi], av_cand[idx]);
                            continue;
                        }
                        HistBin* qh_f = nullptr;
                        if (ug_mode > 0 && !ug_skip_q) {
                            qh_f = sym.ug_qhist.data() + gi * hist_cap;
                            ug_build_q(f, cols[gi], nb, qh_f);
                            snd_build_q(cols[gi], nb, qh_f);
                        }
                        const CatSplitCandidate c = scan_sym_cat_feature(
                            f, nb, n_leaves, hist_fs[gi], leaf_g, leaf_h, leaf_c, total_h, lam,
                            min_h, min_c, min_gain, params, qh_f, ug_lq, ebcat_v, pqp,
                            sym.ebcat.smooth, mck);
                        if (c.valid) {
                            const double sc_r = c.gain - cat_pen(f, c.gain);
                            const double sc = fable_sc(sc_r, f);
                            if (sc > cat_score) {
                                choice.cat = c;
                                cat_score = sc;
                                fable_cat_real = sc_r;
                            }
                        }
                    }
                }
            } else {
                HistBin* hist_f = sym.axis_multi_hists.data();
                const bool allow_wave = (n_cat_act == 1U);
                for (std::size_t idx = 0; idx < n_cat_act; ++idx) {
                    const std::uint32_t f = active_cat[idx];
                    const std::uint16_t nb = ws.layout.num_regular_bins[f];
                    HistBin* prev_f = sym.use_axis_sub
                                          ? (sym.prev_axis_hists.data() +
                                             sym.prev_axis_offsets[f] * sym.max_prev_leaves)
                                          : nullptr;
                    const std::uint8_t* col = bins_base + static_cast<std::size_t>(f) * n;
                    {
                        exp_prof::ScopedTimer prof_ch(exp_prof::global().cat_hist_ns);
                        build_sym_feature_hist(col, rows, n_root, is_contiguous, leaf_ids, g_seq,
                                               h_seq, d, depth_limit, n_leaves, nb, allow_wave,
                                               n_threads, n_small, small_bit, sym, hist_f, prev_f,
                                               leaf_c);
                    }
                    if (cat_is_av(f)) {
                        av_res[idx] = cat_av_eval(f, nb, hist_f, av_cand[idx]);
                        continue;
                    }
                    HistBin* qh_f = nullptr;
                    if (ug_mode > 0 && !ug_skip_q) {
                        qh_f = sym.ug_qhist.data();
                        ug_build_q(f, col, nb, qh_f);
                        snd_build_q(col, nb, qh_f);
                    }
                    const CatSplitCandidate c = scan_sym_cat_feature(
                        f, nb, n_leaves, hist_f, leaf_g, leaf_h, leaf_c, total_h, lam, min_h, min_c,
                        min_gain, params, qh_f, ug_lq, ebcat_v, pqp, sym.ebcat.smooth, mck);
                    if (c.valid) {
                        const double sc_r = c.gain - cat_pen(f, c.gain);
                        const double sc = fable_sc(sc_r, f);
                        if (sc > cat_score) {
                            choice.cat = c;
                            cat_score = sc;
                            fable_cat_real = sc_r;
                        }
                    }
                }
            }
            if (fable_sn > 0.0) {
                cat_score = fable_cat_real;
            }
            if (cat_av_on) {
                // Every ANOVA column's ln p goes to Storey's list (gated ones too, as the
                // prototype's pvals); the family's winner for the shadows (and a non-wy reader) is
                // the best by A1's score T - nu (-2 ln p); wy's pick ranks every column below.
                cat_plain = choice.cat;
                for (std::size_t idx = 0; idx < n_cat_act; ++idx) {
                    const exp_cat::AnovaOut& o = av_res[idx];
                    if (!cat_is_av(active_cat[idx]) || o.none) {
                        continue;
                    }
                    sym.brd_lps.push_back(o.lp);
                    sym.brd_lp_obl.push_back(0);
                    if (av_cand[idx].valid) {
                        cat_avs.push_back(CatAv{av_cand[idx], o.lp});
                        const double sc = o.T + a1_nu * 2.0 * o.lp;
                        if (sc > cat_score) {
                            choice.cat = av_cand[idx];
                            cat_score = sc;
                        }
                    }
                }
            }
            if (choice.cat.valid && (!choice.valid || cat_score > best_score)) {
                choice.kind = NodeKind::Categorical;
                choice.gain = choice.cat.gain;
                choice.valid = true;
                best_score = cat_score;
            }
        }

        // 3. Oblique R_uni splits.
        const bool allow_oblique =
            !(exp_stat_hp::cfg().on && exp_stat_hp::cfg().noobl) &&
            (params.m_mult > 0) &&
            (params.oblique_max_depth < 0 || static_cast<int>(d) <= params.oblique_max_depth) &&
            (ws.oblique.cur_m > 0U);
        if (allow_oblique) {
            // MITER_EXP_BRD=obl: the fit's unit-SD statistics of the eligible codes, once.
            if (sym.brd.obl && !sym.obl_wh.built) {
                // MITER_EXP_BRD=oblraw: linear-coded input columns with their raw values kept by
                // the Dataset get raw moments and raw z (exp_obl::WhitenRaw).
                exp_obl::WhitenRaw raw;
                if (sym.brd.oblraw) {
                    const std::size_t nn = ds.n_num_features();
                    raw.col.assign(nn, nullptr);
                    raw.lo.assign(nn, 0.0);
                    raw.scale.assign(nn, 0.0);
                    for (std::size_t j = 0; j < nn; ++j) {
                        const Q16Quantizer& qz = ds.quantizer(j);
                        if (qz.knots.empty() && !qz.is_constant && qz.scale > 0.0) {
                            raw.col[j] = ds.raw_num_col(j);
                            raw.lo[j] = qz.lo;
                            raw.scale[j] = qz.scale;
                        }
                    }
                }
                sym.obl_wh.build(ds.codes_col_major().data(), ds.n_rows(), ds.n_num_features(),
                                 ws.oblique.all_eligible_num_indices, kQ16SignedNanCode, n_threads,
                                 sym.brd.oblraw ? &raw : nullptr);
            }
            // MITER_EXP_UGAIN and MITER_EXP_BRD=obl search every row (no oblique_sample_rows
            // sample).
            const bool sampled = ug_mode == 0 && !sym.brd.obl && params.oblique_sample_rows > 0 &&
                                 n_root > static_cast<std::size_t>(params.oblique_sample_rows);
            choice.oblique =
                [&]() {
                    exp_prof::ScopedTimer prof_ob(exp_prof::global().oblique_ns);
                    return sampled
                               ? find_sym_oblique_split_sampled(
                                     ds, rows, n_root, is_contiguous, leaf_ids, n_leaves, g_seq,
                                     h_seq, leaf_g, leaf_h, leaf_c, parent_score, tree_index,
                                     static_cast<int>(d), params, ws.oblique, sym)
                               : find_sym_oblique_split(ds, rows, n_root, is_contiguous, leaf_ids,
                                                        n_leaves, g_seq, h_seq, leaf_g, leaf_h,
                                                        leaf_c, parent_score, tree_index,
                                                        static_cast<int>(d), params, ws.oblique,
                                                        sym, nullptr, 0U, depth_limit, n_small,
                                                        small_bit);
                }();
            const double ob_score =
                choice.oblique.valid
                    ? choice.oblique.gain -
                          fam_pen_ordered(obl_k(choice.oblique), choice.oblique.gain, 4U)
                    : 0.0;
            if (choice.oblique.valid && (!choice.valid || ob_score > best_score)) {
                choice.kind = NodeKind::Oblique;
                choice.gain = choice.oblique.gain;
                choice.valid = true;
                best_score = ob_score;
            }
        }

        // 4. Online ordered CTR splits (singles & dynamic category/numeric combinations).
        // MITER_EXP_BRD=ctrbrd: not in the shadows (a TargetMean CTR is built from the unpermuted
        // target; test_ctr_f7.py calibrates without CTR); in the fit the family's winner is
        // charged ln J (Sidak) in the Storey list.
        const bool ctrbrd = sym.brd.ctrbrd && wy;
        // ln J by the portable log1p (the same bits on every platform).
        // MITER_EXP_BRD=ctrnoj: no J charge (ln J = 0: no Sidak, no pen); the sign gate, the
        // shadow exclusion and m_eff + 1 stay.
        const auto ctr_ln_j = [&sym]() {
            if (sym.brd.ctrnoj) {
                return 0.0;
            }
            return exp_noise::log1p_det(std::max(static_cast<double>(sym.ctr_brd_j), 1.0) - 1.0);
        };
        if (allow_ctr && n_cat_act > 0U && !(ctrbrd && in_cal) && !sym.raw_probe) {
            {
                exp_prof::ScopedTimer prof_ctr(exp_prof::global().ctr_ns);
                choice.ctr = find_sym_ctr_split(
                    ds, active_cat, used_projs, leaf_ids, rows, n_root, is_contiguous, n_leaves,
                    g_seq, h_seq, leaf_g, leaf_h, leaf_c, parent_score, lam, min_h, min_c, min_gain,
                    params, tree_index, d, depth_limit, n_small,
                    (d >= 1U && sym.use_axis_sub) ? small_bit.data() : nullptr, n_threads, sym,
                    *ctr_ctx);
            }
            double ctr_score = 0.0;
            if (choice.ctr.valid && ctrbrd) {
                const double lnj = ctr_ln_j();
                const std::size_t n_lp = sym.brd_lps.size();
                ctr_score =
                    choice.ctr.gain -
                    fam_pen_ordered(static_cast<double>(sym.ctr_brd_k), choice.ctr.gain, 5U) -
                    2.0 * lnj * a1_nu;
                if (sym.brd_lps.size() == n_lp + 1U) {
                    sym.brd_lps.back() = exp_a1::log_sidak(sym.brd_lps.back(), lnj);
                }
            } else if (choice.ctr.valid) {
                ctr_score =
                    choice.ctr.gain - fam_pen_ordered(static_cast<double>(params.ctr_max_borders),
                                                      choice.ctr.gain, 5U);
            }
            if (choice.ctr.valid && (!choice.valid || ctr_score > best_score)) {
                choice.kind = NodeKind::Ctr;
                choice.gain = choice.ctr.gain;
                choice.valid = true;
                best_score = ctr_score;
            }
        }

        if (sym.raw_probe && d < sym.raw_level) {
            // MITER_EXP_BRD=raw: a probe's levels above the probed one are the observed path's.
            choice = static_cast<RawProbeState*>(sym.raw_state.get())->forced[d];
        }
        if (!choice.valid) {
            break;
        }
        // MITER_EXP_BRD=wy: a shadow records the level's largest U per family group (depths 0-2
        // only, then stops); the fit's tree charges the oblique family m_obl_eff (Sidak), takes
        // m_bar from Storey over the level's candidates and picks among the family winners by the
        // prototype's expected risk reduction 0.5 q^2 (signal)^2 / T (categoricals: 0.5 q^2 T).
        double wy_u = 0.0;
        double wy_qd = 0.0;
        double wy_devd = 0.0;
        double wy_mbar = 0.0;    // MITER_EXP_BRD=pair: the level's m_bar and null bar, for a
        double wy_nullbar = 0.0; // seeded split's own U after the partition
        bool pair_seeded = false;
        // MITER_EXP_BRD=pair / raw: the within-leaf pair screen of this level (exp_pair,
        // exp_paircat). found: the best pair's U beats the bar H(pairs screened); ch: the seeded
        // split, built when found or (any_u, raw's depth probe) whenever a pair was scored; u: the
        // best pair's U (-1: none).
        struct PairRes {
            double u = -1.0;
            bool found = false;
            SymSplitChoice ch;
        };
        // MITER_EXP_BRD=pairmt: the screen on the fit's threads (0: the sequential path).
        const int pair_nt = sym.brd.pairmt ? std::max(n_threads, 1) : 0;
        const auto pair_run = [&](bool any_u) -> PairRes {
            exp_prof::ScopedTimer prof_pr(exp_prof::global().pair_ns);
            PairRes res;
            // #57 (V4 triage): the pair screens' z statistics are scale-free, but their floors on
            // contrast variances (exp_pair / exp_paircat, 1e-18) are in y units: the gradients and
            // phi go in divided by 2^e ~ sd(y) (a power of two: the same bits when no floor binds).
            const float* g_pair = g_seq;
            const double* phi_pair = sym.ug_phi.data();
            std::vector<float> g_pair_buf;
            std::vector<double> phi_pair_buf;
            {
                int e2 = 0;
                (void)std::frexp(sym.brd_vref, &e2);
                const int e = e2 / 2;
                if (e != 0) {
                    const auto gs = static_cast<float>(std::ldexp(1.0, -e));
                    g_pair_buf.resize(n_root);
                    for (std::size_t t = 0; t < n_root; ++t) {
                        g_pair_buf[t] = g_seq[t] * gs;
                    }
                    phi_pair_buf.resize(sym.ug_phi.size());
                    for (std::size_t l = 0; l < phi_pair_buf.size(); ++l) {
                        phi_pair_buf[l] = std::ldexp(sym.ug_phi[l], -2 * e);
                    }
                    g_pair = g_pair_buf.data();
                    phi_pair = phi_pair_buf.data();
                }
            }
            const bool pair_cat = sym.brd.paircat && ds.n_cat_features() > 0U;
            auto& pc = sym.pair_cols;
            if (pc.key != static_cast<const void*>(&ds) || pc.key_n != n) {
                pc = exp_pair::Columns{};
                pc.key = &ds;
                pc.key_n = n;
                std::vector<std::uint32_t> counts;
                // Without pairall: the first 64 numeric columns in column order (the port's
                // cap); pairall keeps every column and selects per level below.
                for (std::size_t j = 0; j < p_num && (sym.brd.pairall || pc.feature.size() < 64U);
                     ++j) {
                    const std::size_t f = ds.num_feature_indices()[j];
                    if (f >= ds.n_input_features()) {
                        continue; // MITER_EXP_QB=dual copies: the same column
                    }
                    const auto& bnr = ds.binner(f);
                    const std::uint32_t nb = bnr.num_bins;
                    if (nb < 2U) {
                        continue;
                    }
                    counts.assign(nb, 0U);
                    std::size_t nv = 0U;
                    const std::uint8_t* col = bins_base + f * n;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (col[i] < nb) {
                            ++counts[col[i]];
                            ++nv;
                        }
                    }
                    if (nv == 0U) {
                        continue;
                    }
                    pc.feature.push_back(static_cast<std::uint32_t>(f));
                    pc.med.push_back(exp_pair::median_bin(counts, nv, nb));
                    pc.nan_bin.push_back(bnr.nan_bin());
                }
            }
            exp_pair::Columns pc_sel;
            if (sym.brd.pairall) {
                pc_sel = exp_pair::select_columns(pc, bins_base, n, rows, is_contiguous, n_root,
                                                  leaf_ids, n_leaves, g_pair, h_seq, phi_pair,
                                                  leaf_c, min_c, nullptr, pair_nt);
            }
            const exp_pair::Columns& pcs = sym.brd.pairall ? pc_sel : pc;
            exp_pair::Seed seed =
                exp_pair::screen(pcs, bins_base, n, rows, is_contiguous, n_root, leaf_ids, n_leaves,
                                 g_pair, h_seq, phi_pair, leaf_c, min_c, pair_nt);
            // MITER_EXP_BRD=paircat: the (num, cat) and (cat, cat) pairs after the (num, num)
            // ones (a later kind must beat the best so far strictly), one bar H(all pairs).
            exp_paircat::Result pcr;
            if (pair_cat) {
                exp_paircat::CatCols cc;
                for (const std::size_t f : ds.cat_feature_indices()) {
                    cc.feature.push_back(static_cast<std::uint32_t>(f));
                    cc.nb.push_back(ws.layout.num_regular_bins[f]);
                    cc.n_cats.push_back((f < sym.a1_codes.size())
                                            ? static_cast<std::uint32_t>(sym.a1_codes[f])
                                            : 0U);
                }
                const std::size_t p_nn = pcs.feature.size();
                const double u_nn = (p_nn >= 2U) ? seed.u : -1.0;
                pcr = exp_paircat::screen(pcs, cc, bins_base, n, rows, is_contiguous, n_root,
                                          leaf_ids, n_leaves, g_pair, h_seq, phi_pair, leaf_c,
                                          min_c, u_nn, pair_nt);
                const std::size_t nn_pairs = p_nn * (p_nn >= 2U ? p_nn - 1U : 0U) / 2U;
                const double n_pairs = static_cast<double>(nn_pairs + pcr.n_pairs);
                const double bar = exp_brd::harmonic_H(std::max(n_pairs, 1.0));
                const double u_best = std::max(u_nn, pcr.u);
                seed.found = n_pairs > 0.0 && u_best > bar;
                if (pcr.u > u_nn && !pcr.is_cat) {
                    seed.feature = pcr.feature;
                    seed.bin = pcr.bin;
                    seed.has2 = false; // a (num, cat) pair: its numeric column
                }
                if (!(pcr.u > u_nn)) {
                    pcr.is_cat = false;
                }
            }
            res.u = pair_cat ? std::max((pcs.feature.size() >= 2U) ? seed.u : -1.0, pcr.u) : seed.u;
            res.found = seed.found;
            // A Seed that scored no pair keeps its defaults (feature 0, bin 0, u = 0): building a
            // split from it reads a column that may be constant (no edges) or categorical. RAW's
            // probe only needs a pair winner that was actually scored (u > 0).
            const bool build = seed.found || (any_u && res.u > 0.0);
            if (build && pcr.is_cat) {
                // A (cat, cat) winner: its first column split by the singular-vector median.
                LeafBuf<double> gl(leaf_buf_n(n_leaves));
                LeafBuf<double> hl(leaf_buf_n(n_leaves));
                LeafBuf<double> ga(leaf_buf_n(n_leaves));
                LeafBuf<double> ha(leaf_buf_n(n_leaves));
                const std::uint8_t* col = bins_base + static_cast<std::size_t>(pcr.feature) * n;
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                    const std::size_t l = leaf_ids[t];
                    ga[l] += static_cast<double>(g_seq[t]);
                    ha[l] += static_cast<double>(h_seq[t]);
                    if (b < pcr.mask.size() && pcr.mask[b] != 0U) {
                        gl[l] += static_cast<double>(g_seq[t]);
                        hl[l] += static_cast<double>(h_seq[t]);
                    }
                }
                const double lam2 = params.lambda_l2;
                double pg = 0.0;
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    const double gr = ga[l] - gl[l];
                    const double hr = ha[l] - hl[l];
                    pg += gl[l] * gl[l] / (hl[l] + lam2) + gr * gr / (hr + lam2) -
                          ga[l] * ga[l] / (ha[l] + lam2);
                }
                CatSplitCandidate cs;
                cs.feature = pcr.feature;
                cs.gain = pg;
                cs.default_go_left = false;
                for (std::size_t b = 0; b < pcr.mask.size(); ++b) {
                    if (pcr.mask[b] != 0U) {
                        cat_bitset_set(cs.left_bitset, static_cast<std::uint8_t>(b));
                    }
                }
                cs.valid = true;
                res.ch.cat = cs;
                res.ch.kind = NodeKind::Categorical;
                res.ch.gain = pg;
                res.ch.valid = true;
            } else if (build) {
                // The seeded split's gain over the level's leaves: column f left iff bin <= mb
                // (NaN left).
                const auto seed_gain = [&](std::uint32_t f, std::uint8_t mb) {
                    LeafBuf<double> gl(leaf_buf_n(n_leaves));
                    LeafBuf<double> hl(leaf_buf_n(n_leaves));
                    LeafBuf<double> ga(leaf_buf_n(n_leaves));
                    LeafBuf<double> ha(leaf_buf_n(n_leaves));
                    const std::uint8_t* col = bins_base + static_cast<std::size_t>(f) * n;
                    const std::uint8_t nanb = ds.binner(f).nan_bin();
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                        const std::size_t l = leaf_ids[t];
                        ga[l] += static_cast<double>(g_seq[t]);
                        ha[l] += static_cast<double>(h_seq[t]);
                        if (b <= mb || b == nanb) {
                            gl[l] += static_cast<double>(g_seq[t]);
                            hl[l] += static_cast<double>(h_seq[t]);
                        }
                    }
                    const double lam2 = params.lambda_l2;
                    double pg = 0.0;
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        const double gr = ga[l] - gl[l];
                        const double hr = ha[l] - hl[l];
                        pg += gl[l] * gl[l] / (hl[l] + lam2) + gr * gr / (hr + lam2) -
                              ga[l] * ga[l] / (ha[l] + lam2);
                    }
                    return pg;
                };
                double pg = seed_gain(seed.feature, seed.bin);
                if (sym.brd.wpair && seed.has2) {
                    // MITER_EXP_BRD=wpair: the pair's column whose median split gains more (an
                    // interaction is symmetric in its two columns; ties keep the first).
                    const double pg2 = seed_gain(seed.feature2, seed.bin2);
                    if (pg2 > pg) {
                        pg = pg2;
                        seed.feature = seed.feature2;
                        seed.bin = seed.bin2;
                    }
                }
                AxisSplitCandidate ax;
                ax.gain = pg;
                ax.feature = seed.feature;
                ax.bin_idx = seed.bin;
                ax.threshold_u16 = ds.binner(seed.feature).edges[seed.bin];
                ax.nan_go_left = true;
                ax.valid = true;
                res.ch.axis = ax;
                res.ch.kind = NodeKind::Axis;
                res.ch.gain = pg;
                res.ch.valid = true;
            }
            return res;
        };
        if (wy && in_cal && sym.raw_probe) {
            // MITER_EXP_BRD=raw (RELAY RAW's level table, scan7.kernel): at the probed level the
            // largest U = -ln p_adj over the axis / categorical candidates and over the oblique
            // ones (uncharged, as a WY shadow records them), the pair screen's best U, and each
            // family's best split; then the probe stops.
            if (d == sym.raw_level) {
                auto* rs = static_cast<RawProbeState*>(sym.raw_state.get());
                double bac = 0.0;
                double bob = 0.0;
                for (std::size_t i = 0; i < sym.brd_lps.size(); ++i) {
                    const double u = -sym.brd_lps[i];
                    if (sym.brd_lp_obl[i] != 0) {
                        bob = std::max(bob, u);
                    } else {
                        bac = std::max(bac, u);
                    }
                }
                const auto raw_lp = [&](exp_a1::Family fam, double k, double gain) {
                    if (!(a1_nu > 0.0)) {
                        return 0.0;
                    }
                    const double s_pb = a1_s_lv / pb_va;
                    const double c = (gain / a1_nu + a1_shift) / pb_va;
                    const double cf = std::isfinite(c) ? c : ((c > 0.0) ? 1e300 : -1e300);
                    const double c0 = std::max(cf, 0.0);
                    return exp_a1::log_p_adj(fam, c0, s_pb, a1_eps_at(c0), k);
                };
                double best_u = -std::numeric_limits<double>::infinity();
                SymSplitChoice wac = choice;
                wac.valid = false;
                const auto take = [&](NodeKind kind, double u, double gain) {
                    if (u > best_u) {
                        best_u = u;
                        wac.kind = kind;
                        wac.gain = gain;
                        wac.valid = true;
                        return true;
                    }
                    return false;
                };
                if (choice.axis.valid) {
                    const double k = sym.a1_codes[choice.axis.feature] - 1.0;
                    (void)take(NodeKind::Axis, -raw_lp(exp_a1::Family::Scan, k, choice.axis.gain),
                               choice.axis.gain);
                }
                const CatSplitCandidate& cat_sc = cat_av_on ? cat_plain : choice.cat;
                if (cat_sc.valid) {
                    const double n_cats = sym.a1_codes[cat_sc.feature];
                    const bool oh = cat_onehot(n_cats);
                    pb_va = pbox_va_of(cat_sc.feature);
                    const double lp =
                        (ebcat_pen && !oh)
                            ? raw_lp(exp_a1::Family::Scan, ebcat_cuts(n_cats), cat_sc.gain)
                            : raw_lp(oh ? exp_a1::Family::OneHot : exp_a1::Family::Grouped, n_cats,
                                     cat_sc.gain);
                    pb_va = 1.0;
                    if (take(NodeKind::Categorical, -lp, cat_sc.gain)) {
                        wac.cat = cat_sc;
                    }
                }
                for (const CatAv& av : cat_avs) {
                    if (take(NodeKind::Categorical, -av.lp, av.cand.gain)) {
                        wac.cat = av.cand;
                    }
                }
                rs->win = {};
                rs->win[0] = wac;
                if (choice.oblique.valid) {
                    rs->win[1] = choice;
                    rs->win[1].kind = NodeKind::Oblique;
                    rs->win[1].gain = choice.oblique.gain;
                }
                double upair = 0.0;
                const bool rf_skip_pair =
                    exp_fast::cfg().rawfast &&
                    (d >= 3U || rs->raw_skip_pair_null ||
                     (rs->raw_u0_target > 0.0 && std::max(bac, bob) >= rs->raw_u0_target));
                if (!rf_skip_pair && (p_num >= 2U || (sym.brd.paircat && ds.n_cat_features() > 0U))) {
                    const PairRes pr = pair_run(true);
                    upair = std::max(pr.u, 0.0);
                    if (pr.ch.valid) {
                        rs->win[2] = pr.ch;
                    }
                }
                rs->u = {bac, bob, upair};
                rs->reached = true;
                break;
            }
        } else if (wy && in_cal) {
            double bac = 0.0;
            double bob = 0.0;
            for (std::size_t i = 0; i < sym.brd_lps.size(); ++i) {
                const double u = -sym.brd_lps[i];
                if (sym.brd_lp_obl[i] != 0) {
                    bob = std::max(bob, u);
                } else {
                    bac = std::max(bac, u);
                }
            }
            if (d < 3U) {
                sym.brd_sh_ac[d] = bac;
                sym.brd_sh_ob[d] = bob;
            }
            if (d == 0U) {
                sym.brd_sh_mac = static_cast<double>(n_num_act + n_cat_act);
                sym.brd_sh_mob = allow_oblique ? static_cast<double>(ws.oblique.cur_m) : 0.0;
            }
            if (d >= 2U) {
                break;
            }
        } else if (wy_fit) {
            const auto& cal = sym.brd_streams[sym.maxt_stream].cal[d];
            const double lt_ob = detm::log_det(std::max(cal.m_obl_eff, 1.0));
            for (std::size_t i = 0; i < sym.brd_lps.size(); ++i) {
                if (sym.brd_lp_obl[i] != 0) {
                    sym.brd_lps[i] = exp_a1::log_sidak(sym.brd_lps[i], lt_ob);
                }
            }
            // MITER_EXP_BRD=ctrbrd: the charged CTR family is one more test than the shadows saw.
            const double meff_ctr =
                (ctrbrd && allow_ctr && n_cat_act > 0U) ? cal.meff + 1.0 : cal.meff;
            // MITER_EXP_BRD=wbar: m_bar = m_eff, so the bar is the WY-calibrated u0 (c_null
            // H(m_eff);
            // + 1 family under ctrbrd) and q uses the same count; Storey's ksig counts the
            // sampling noise of the p-value list as signal and lowers the bar on pure noise.
            const double m_bar =
                sym.brd.wbar ? meff_ctr : exp_brd::storey_mbar(sym.brd_lps, meff_ctr);
            const double qbar_mult = exp_stat_hp::cfg().on ? exp_stat_hp::cfg().qbar : 1.0;
            const double m_bar_q = std::max(1.0, m_bar * qbar_mult);
            const double null_bar = qbar_mult * cal.c_null * exp_brd::harmonic_H(m_bar);
            if (const char* wd =
                    std::getenv("MITER_EXP_WIDE_DIAG"); // NOLINT(concurrency-mt-unsafe)
                wd != nullptr && *wd == '2') {
                // Diagnostic only (notes/wide_fix_v4 item 1): the level's Storey inputs.
                const double ms = exp_brd::storey_mbar(sym.brd_lps, meff_ctr);
                std::size_t l05 = 0U;
                std::size_t g50 = 0U;
                for (const double l : sym.brd_lps) {
                    l05 += (l <= std::log(0.05)) ? 1U : 0U;
                    g50 += (l > std::log(0.5)) ? 1U : 0U;
                }
                (void)std::fprintf(
                    stderr,
                    "wide_diag level: tree=%zu d=%zu n_lp=%zu meff=%.4g storey=%.4g "
                    "c_null=%.4g u0=%.4g frac_p<=.05=%.4f frac_p>.5=%.4f\n",
                    tree_index, d, sym.brd_lps.size(), meff_ctr, ms, cal.c_null, cal.u0,
                    static_cast<double>(l05) /
                        static_cast<double>(std::max<std::size_t>(sym.brd_lps.size(), 1U)),
                    static_cast<double>(g50) /
                        static_cast<double>(std::max<std::size_t>(sym.brd_lps.size(), 1U)));
            }
            const auto lp_of = [&](exp_a1::Family fam, double k, double gain) {
                if (!(a1_nu > 0.0)) {
                    return 0.0;
                }
                const double s_pb = a1_s_lv / pb_va;
                const double c = (gain / a1_nu + a1_shift) / pb_va;
                const double cf = std::isfinite(c) ? c : ((c > 0.0) ? 1e300 : -1e300);
                const double c0 = std::max(cf, 0.0);
                return exp_a1::log_p_adj(fam, c0, s_pb, a1_eps_at(c0), k);
            };
            const double nu_tot = a1_nu * a1_s;
            double best_risk = -1.0;
            double best_u = -std::numeric_limits<double>::infinity();
            double max_u = -std::numeric_limits<double>::infinity();
            NodeKind best_kind = choice.kind;
            int cur_cat = -1;  // catanova: the ANOVA candidate being considered (-1: the scan's)
            int best_cat = -1; // ... and the one that won
            const auto consider = [&](NodeKind kind, double lp, double gain_obs, bool is_cat,
                                      double pen, std::uint64_t fable_key) {
                const double gain = fable_gain(gain_obs, fable_key); // sn: the noisy score
                const double u = -lp;
                max_u = std::max(max_u, u);
                const double q = exp_brd::sbb_q(u, m_bar);
                const double t = gain + nu_tot;
                double risk = 0.0;
                if (is_cat && sym.brd.catfix) {
                    // MITER_EXP_BRD=catfix: a grouped categorical's (shrunken) signal; one-hot
                    // categoricals come here as ordered families (is_cat = false).
                    const double sr_cat = std::max(std::max(gain, 0.0) - pen, 0.0);
                    risk = 0.5 * q * q * sr_cat;
                } else if (is_cat) {
                    risk = 0.5 * q * q * std::max(t, 0.0);
                } else {
                    const double sr = std::max(std::max(gain, 0.0) - pen, 0.0);
                    risk = (sr > 0.0) ? 0.5 * q * q * sr * sr / std::max(t, 1e-30 * sym.brd_vref)
                                      : 0.0;
                }
                if (risk > best_risk || (risk == best_risk && u > best_u)) {
                    best_risk = risk;
                    best_u = u;
                    best_kind = kind;
                    best_cat = cur_cat;
                }
            };
            if (choice.axis.valid) {
                const double k = sym.a1_codes[choice.axis.feature] - 1.0;
                consider(NodeKind::Axis, lp_of(exp_a1::Family::Scan, k, choice.axis.gain),
                         choice.axis.gain, false, 0.0, choice.axis.feature);
            }
            const CatSplitCandidate& cat_sc = cat_av_on ? cat_plain : choice.cat;
            if (cat_sc.valid) {
                const double n_cats = sym.a1_codes[cat_sc.feature];
                const bool oh = cat_onehot(n_cats);
                pb_va = pbox_va_of(cat_sc.feature);
                const double lp = (ebcat_pen && !oh)
                                      ? lp_of(exp_a1::Family::Scan, ebcat_cuts(n_cats), cat_sc.gain)
                                      : lp_of(oh ? exp_a1::Family::OneHot : exp_a1::Family::Grouped,
                                              n_cats, cat_sc.gain);
                consider(NodeKind::Categorical, lp, cat_sc.gain, !(sym.brd.catfix && oh), 0.0,
                         cat_sc.feature);
                pb_va = 1.0;
            }
            // catanova: every ANOVA column with a partition, on 0.5 q^2 T_shr (catfix's grouped
            // risk; the prototype's cat branch of Pass 2).
            for (std::size_t j = 0; j < cat_avs.size(); ++j) {
                cur_cat = static_cast<int>(j);
                consider(NodeKind::Categorical, cat_avs[j].lp, cat_avs[j].cand.gain, true, 0.0,
                         cat_avs[j].cand.feature);
            }
            cur_cat = -1;
            if (choice.oblique.valid) {
                const double lp = exp_a1::log_sidak(
                    lp_of(exp_a1::Family::Scan, obl_k(choice.oblique), choice.oblique.gain), lt_ob);
                consider(NodeKind::Oblique, lp, choice.oblique.gain, false, 2.0 * lt_ob * a1_nu,
                         0xFFFFFFF0ULL);
            }
            const bool ctr_eb_cat =
                (exp_fast::cfg().ctrfix || exp_fast::cfg().ctrfix_eb) && sym.ebcat.ctr &&
                sym.brd.catfix;
            if (choice.ctr.valid && ctrbrd) {
                const double lnj = ctr_ln_j();
                consider(
                    NodeKind::Ctr,
                    exp_a1::log_sidak(lp_of(exp_a1::Family::Scan,
                                            static_cast<double>(sym.ctr_brd_k), choice.ctr.gain),
                                      lnj),
                    choice.ctr.gain, ctr_eb_cat, 2.0 * lnj * a1_nu, 0xFFFFFFF1ULL);
            } else if (choice.ctr.valid) {
                consider(NodeKind::Ctr,
                         lp_of(exp_a1::Family::Scan, static_cast<double>(params.ctr_max_borders),
                               choice.ctr.gain),
                         choice.ctr.gain, ctr_eb_cat, 0.0, 0xFFFFFFF1ULL);
            }
            choice.kind = best_kind;
            if (cat_av_on && best_kind == NodeKind::Categorical) {
                choice.cat =
                    (best_cat >= 0) ? cat_avs[static_cast<std::size_t>(best_cat)].cand : cat_plain;
            }
            choice.gain = (best_kind == NodeKind::Axis)          ? choice.axis.gain
                          : (best_kind == NodeKind::Categorical) ? choice.cat.gain
                          : (best_kind == NodeKind::Oblique)     ? choice.oblique.gain
                                                                 : choice.ctr.gain;
            wy_u = best_u;
            wy_qd = exp_brd::sbb_q(best_u, m_bar_q);
            wy_devd = best_u - null_bar;
            wy_mbar = m_bar;
            wy_nullbar = null_bar;
            const bool pair_cat = sym.brd.paircat && ds.n_cat_features() > 0U;
            if (sym.brd.pair && !pair_skip_this_tree && d + 2U <= depth_limit && d <= 2U &&
                wy_devd <= 0.0 && (p_num >= 2U || pair_cat)) {
                // MITER_EXP_BRD=pair: no net evidence at depth <= 2; a significant 2-way
                // interaction inside the leaves seeds the level with its first column at the
                // median bin and keeps the lookahead from stopping (sim_brd_v21.py:1315-1341).
                const PairRes pr = pair_run(false);
                pair_tried_this_tree = true;
                pair_hit_this_tree = pair_hit_this_tree || pr.found;
                wy_pairf[d] = pr.found ? 2 : 1;
                if (pr.found) {
                    if (pr.ch.kind == NodeKind::Categorical) {
                        choice.cat = pr.ch.cat;
                    } else {
                        choice.axis = pr.ch.axis;
                    }
                    choice.kind = pr.ch.kind;
                    choice.gain = pr.ch.gain;
                    pair_seeded = true;
                }
            }
            // stop / step: the tree's largest candidate net evidence over its levels, as
            // test_stop_f8.py's hook sees every sbb_post_prob_v2 call of the ranking pass.
            if (std::isfinite(max_u) && max_u - null_bar > sym.brd_dev) {
                sym.brd_dev = max_u - null_bar;
                sym.brd_q = exp_brd::sbb_q(max_u, m_bar);
            }
        }
        static_cast<void>(wy_u);
        // A1-SF in the fit's trees (B2 has no level stop): the level exists only if some family's
        // gain is above min_gain_to_split.
        if (a1sf_use && b2 == 0 && !(a1sf_level_gain > params_in.min_gain_to_split)) {
            break;
        }
        if (!in_cal && sym.brd.stop && sym.maxt.on && !wy && nu > 0.0 && d == 0U) {
            // MITER_EXP_BRD=stop (BRD v2.1 F8): the root level's evidence above MAXT's bar, in
            // units of 2 nu (a chi-square's -log p is about half its statistic): about nats, as
            // the prototype's dev_0 = U_0 - null_bar_0 (REPORT.md §3.2). Root only: the max over
            // a B2=sf tree's levels is biased up under the null (notes/miter_v2/PORT_W1.md).
            sym.brd_dev = (choice.gain - sym.maxt.kappa * sym.maxt_tau[d] * nu) / (2.0 * nu);
        }
        if (in_cal) {
            // SFLIP shadow: record the level's best gain and null scale; the shadow never stops.
            sym.maxt_raw[d] = choice.gain;
            sym.maxt_nu[d] = nu;
            sym.maxt_tau[d] = (nu > 0.0) ? choice.gain / nu : 0.0;
        } else if (b2_sf) {
            b2_sf_score[d] = choice.gain - sym.maxt.kappa * sym.maxt_tau[d] * nu;
        } else if (maxt_stop && d >= static_cast<std::size_t>(sym.maxt.floor) &&
                   !(choice.gain > sym.maxt.kappa * sym.maxt_tau[d] * nu)) {
            // MAXT: the level does not beat kappa times the expected null winner; the tree stops
            // at depth d (nothing of the level is recorded).
            break;
        }
        if (!in_cal && allow_ctr &&
            (choice.kind == NodeKind::Categorical || choice.kind == NodeKind::Ctr)) {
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
        } else if (choice.kind == NodeKind::Ctr && !in_cal) {
            if (!b2_defer_ctr) {
                choice.ctr_id = ctr_ctx->state->register_ctr(
                    choice.ctr.proj, choice.ctr.kind, ctr_ctx->target_id, choice.ctr.prior_id,
                    choice.ctr.prior_value, *ctr_ctx->model);
            }
            add_unique_ctr_proj(used_projs, choice.ctr.proj);
        } else if (choice.kind == NodeKind::Ctr) {
            add_unique_ctr_proj(used_projs, choice.ctr.proj); // SFLIP shadow: not registered
        }
        level_splits[d] = choice;
        actual_depth = d + 1U;
        if (a1 > 0) {
            // The chosen family's look-elsewhere term (B2=pen).
            if (choice.kind == NodeKind::Axis) {
                const double k = sym.a1_codes[choice.axis.feature] - 1.0;
                b2_pen[d] = a1_le(exp_a1::Family::Scan, k, choice.gain, axis_cls(k));
            } else if (choice.kind == NodeKind::Categorical) {
                const double n_cats = sym.a1_codes[choice.cat.feature];
                const bool oh = cat_onehot(n_cats);
                b2_pen[d] = (ebcat_pen && !oh)
                                ? a1_le(exp_a1::Family::Scan, ebcat_cuts(n_cats), choice.gain,
                                        std::size_t{3})
                                : a1_le(oh ? exp_a1::Family::OneHot : exp_a1::Family::Grouped,
                                        n_cats, choice.gain, oh ? std::size_t{2} : std::size_t{3});
            } else if (choice.kind == NodeKind::Oblique) {
                b2_pen[d] = a1_le(exp_a1::Family::Scan, obl_k(choice.oblique), choice.gain, 4U);
            } else {
                b2_pen[d] = a1_le(exp_a1::Family::Scan, static_cast<double>(params.ctr_max_borders),
                                  choice.gain, 5U);
            }
        } else {
            b2_pen[d] = psel ? std::max(choice.gain - best_score, 0.0) : 0.0;
        }
        double honest_parent = 0.0;
        LeafBuf<double> honest_pg(leaf_buf_n(n_leaves));
        LeafBuf<double> honest_ph(leaf_buf_n(n_leaves));
        LeafBuf<std::int32_t> honest_pc(leaf_buf_n(n_leaves));
        if (honest) {
            honest_parent = honest_score(n_leaves, leaf_g, leaf_c);
        }
        if (honest || ug_mode == 2 || b2 > 0 || wy_fit) {
            // The parents, to undo the level (H3's check, MITER_EXP_UGAIN's LCB check).
            std::copy_n(&leaf_g[0], n_leaves, &honest_pg[0]);
            std::copy_n(&leaf_h[0], n_leaves, &honest_ph[0]);
            std::copy_n(&leaf_c[0], n_leaves, &honest_pc[0]);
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
            if (ctr_oob) {
                if (!oob_ctr_used) {
                    ws.oob_ctr_bits.assign(n, 0U);
                    oob_ctr_used = true;
                }
                std::uint8_t* bits = ws.oob_ctr_bits.data();
                const auto bit = static_cast<std::uint8_t>(1U << d);
                for (const std::uint32_t r : ws.oob_rows) {
                    bits[r] |= (win_bins[r] <= win_b) ? std::uint8_t{0} : bit;
                }
            }
            advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                               h_seq, leaf_g, leaf_h, leaf_c,
                               [win_bins, rows, is_contiguous, win_b](std::size_t t) noexcept {
                                   return win_bins[is_contiguous ? t : rows[t]] <= win_b;
                               });
        } else {
            const auto& ob = choice.oblique;
            if (ob.fine) {
                // MITER_EXP_BRD=oblfine: the evaluator's rule on the fine codes
                // (model/oblique_route.hpp).
                const std::int32_t* fc = ds.fine_codes();
                const std::int32_t* f0 = fc + static_cast<std::size_t>(ob.num_indices[0]) * n;
                const std::int32_t* f1 = fc + static_cast<std::size_t>(ob.num_indices[1]) * n;
                const std::int32_t* f2 =
                    (ob.k == 3U) ? (fc + static_cast<std::size_t>(ob.num_indices[2]) * n) : f0;
                Node nd;
                nd.oblique_k = ob.k;
                nd.nan_go_left = ob.nan_go_left;
                nd.oblique_fine = true;
                nd.oblique_nan_fill = ob.nan_fill;
                nd.oblique_threshold_i64 = ob.threshold;
                for (std::uint8_t q = 0; q < ob.k; ++q) {
                    nd.oblique_weights[q] = ob.weights[q];
                    nd.oblique_fill[q] = ob.fill[q];
                }
                advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq,
                                   h_seq, leaf_g, leaf_h, leaf_c,
                                   [f0, f1, f2, rows, is_contiguous, nd](std::size_t t) noexcept {
                                       const std::size_t idx = is_contiguous ? t : rows[t];
                                       const std::int32_t cs[3] = {f0[idx], f1[idx], f2[idx]};
                                       return oblique_fine_goes_left(nd, cs);
                                   });
            } else if (ob.k <= 3U) {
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
                if (ob.nan_fill) {
                    // MITER_EXP_BRD=oblnan0: the evaluator's rule (model/oblique_route.hpp).
                    Node nd;
                    nd.oblique_k = ob.k;
                    nd.nan_go_left = nan_left;
                    nd.threshold_i32 = thr;
                    for (std::uint8_t q = 0; q < ob.k; ++q) {
                        nd.oblique_weights[q] = ob.weights[q];
                        nd.oblique_fill[q] = ob.fill[q];
                    }
                    advance_sym_leaves(
                        choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym, g_seq, h_seq,
                        leaf_g, leaf_h, leaf_c,
                        [c0, c1, c2, rows, is_contiguous, nd](std::size_t t) noexcept {
                            const std::size_t idx = is_contiguous ? t : rows[t];
                            const std::int16_t cs[3] = {c0[idx], c1[idx], c2[idx]};
                            return oblique_fill_goes_left(nd, cs);
                        });
                } else {
                    advance_sym_leaves(choice, leaf_ids, n_root, next_leaves, params.n_jobs, sym,
                                       g_seq, h_seq, leaf_g, leaf_h, leaf_c,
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
                }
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
        if (ug_mode > 0 && !ug_skip_q) {
            ug_leaf_q_sums(next_leaves);
            if (ug_mode == 2 && !in_cal) {
                // LCB of the chosen split's debiased gain D = sum_i d_i, where row i of child c
                // (parent p) has d_i = g_i * ((G_c - g_i) / (H_c + lam) - (G_p - g_i) / (H_p +
                // lam)). SE^2 = sum d_i^2 - D^2 / n over the rows the search saw. Not kept when
                // D - z * SE <= 0.
                LeafBuf<double> ua(leaf_buf_n(n_leaves));
                LeafBuf<double> ub(leaf_buf_n(n_leaves));
                for (std::size_t c = 0; c < next_leaves; ++c) {
                    const std::size_t pl = c >> 1U;
                    const double hc = leaf_h[c] + lam;
                    const double hp = honest_ph[pl] + lam;
                    if (leaf_c[c] > 0 && hc > 0.0 && hp > 0.0) {
                        ua[c] = leaf_g[c] / hc - honest_pg[pl] / hp;
                        ub[c] = 1.0 / hc - 1.0 / hp;
                    }
                }
                double sum_d = 0.0;
                double sum_d2 = 0.0;
                std::size_t n_eff = 0U;
                for (std::size_t t = 0; t < n_root; ++t) {
                    const auto gv = static_cast<double>(g_seq[t]);
                    if (gv == 0.0 && h_seq[t] == 0.0F) {
                        continue; // H3's half B (or a zero-weight row): not seen by the search
                    }
                    const LeafId c = leaf_ids[t];
                    const double di = gv * (ua[c] - gv * ub[c]);
                    sum_d += di;
                    sum_d2 += di * di;
                    ++n_eff;
                }
                const double var =
                    (n_eff > 0U)
                        ? std::max(0.0, sum_d2 - (sum_d * sum_d) / static_cast<double>(n_eff))
                        : 0.0;
                if (sum_d - sym.ucfg.z * std::sqrt(var) <= 0.0) {
                    for (std::size_t t = 0; t < n_root; ++t) {
                        leaf_ids[t] = static_cast<LeafId>(leaf_ids[t] >> 1U);
                    }
                    std::copy_n(&honest_pg[0], n_leaves, &leaf_g[0]);
                    std::copy_n(&honest_ph[0], n_leaves, &leaf_h[0]);
                    std::copy_n(&honest_pc[0], n_leaves, &leaf_c[0]);
                    actual_depth = d;
                    break;
                }
            }
        }
        if (b2 > 0) {
            // The level's debiased gain over the rows the search saw: sum (G^2 - Q) / (H + lam),
            // children minus parents (Q = sum of g^2; a parent's Q is its children's sum).
            LeafBuf<double> qc(leaf_buf_n(n_leaves));
            if (ug_mode > 0) {
                std::copy_n(&leaf_q[0], next_leaves, &qc[0]);
            } else {
                for (std::size_t t = 0; t < n_root; ++t) {
                    const auto gv = static_cast<double>(g_seq[t]);
                    qc[leaf_ids[t]] += gv * gv;
                }
            }
            double dg = 0.0;
            for (std::size_t c = 0; c < next_leaves; ++c) {
                if (leaf_c[c] > 0 && leaf_h[c] + lam > 0.0) {
                    // MITER_EXP_UGAIN=pq: the children's pooled-noise Q (as the search scored).
                    const double q = (pqp == nullptr)
                                         ? qc[c]
                                         : sym_detail::ug_child_q(pqp, c >> 1U, leaf_g[c],
                                                                  leaf_h[c], leaf_c[c], qc[c]);
                    dg += (leaf_g[c] * leaf_g[c] - q) /
                          sym_detail::ug_den(leaf_g[c], leaf_h[c], lam, pqp ? sh_r : 0.0,
                                             static_cast<double>(leaf_c[c]) * sh_hc);
                }
            }
            for (std::size_t pl = 0; pl < n_leaves; ++pl) {
                if (honest_pc[pl] > 0 && honest_ph[pl] + lam > 0.0) {
                    const double hs =
                        exp_noise::sec_h(honest_pg[pl], honest_ph[pl], pqp ? sh_r : 0.0,
                                         static_cast<double>(honest_pc[pl]) * sh_hc);
                    const double qp = (pqp == nullptr)
                                          ? qc[2U * pl] + qc[2U * pl + 1U]
                                          : (pqp->q_raw_h ? honest_ph[pl] : hs) * pqp->phi[pl];
                    dg -= (honest_pg[pl] * honest_pg[pl] - qp) / (hs + lam);
                }
            }
            b2_gain[d] = (b2 == 3) ? b2_sf_score[d] : dg - ((b2 == 2) ? b2_pen[d] : 0.0);
        }
        if (honest) {
            honest_leaf_stats(next_leaves);
            if (!in_cal && d >= honest_from &&
                honest_score(next_leaves, leaf_g, leaf_c) - honest_parent <= 0.0) {
                // Not kept: undo the level (leaf id = parent << 1 | side). As in the stage-4
                // switch, what choosing it recorded (a registered CTR, the categorical gain
                // tally) stays.
                for (std::size_t t = 0; t < n_root; ++t) {
                    leaf_ids[t] = static_cast<LeafId>(leaf_ids[t] >> 1U);
                }
                std::copy_n(&honest_pg[0], n_leaves, &leaf_g[0]);
                std::copy_n(&honest_ph[0], n_leaves, &leaf_h[0]);
                std::copy_n(&honest_pc[0], n_leaves, &leaf_c[0]);
                actual_depth = d;
                break;
            }
        }
        if (wy_fit) {
            // MITER_EXP_BRD=wy: the chosen split's per-leaf evidence (T_l = the self-concordant
            // 2LL gain, nu_l = the level's phi_l: Var(g) / h), its pooled 1-df part c_main and the
            // variances of the level's main effect and of the interactions below it (the
            // prototype's coupled allocation: q_d x excess evidence / information).
            // A cell range [p0, p1) of parent cells (all of them; MITER_EXP_BRD=shexbp: one class's
            // block under MITER_EXP_MC=shex).
            struct LvStat {
                double c_tot = 0.0;
                double c_main = 0.0;
                double c_int = 0.0;
                double w_sum = 0.0;
                double w_int = 0.0;
                double nu_leaf = 0.0;
                std::size_t s_sp = 0U;
            };
            const auto lv_stat = [&](std::size_t p0, std::size_t p1) {
                LvStat st;
                double so_z = 0.0;
                double s_om = 0.0;
                double w2_sum = 0.0;
                double nu_sum = 0.0;
                const std::int32_t mc1 = std::max<std::int32_t>(min_c, 1);
                for (std::size_t pl = p0; pl < p1; ++pl) {
                    const std::size_t cl = 2U * pl;
                    const std::size_t cr = cl + 1U;
                    if (leaf_c[cl] < mc1 || leaf_c[cr] < mc1 || !(leaf_h[cl] > 1e-12) ||
                        !(leaf_h[cr] > 1e-12)) {
                        continue;
                    }
                    const double capl = static_cast<double>(leaf_c[cl]) * sh_hc;
                    const double capr = static_cast<double>(leaf_c[cr]) * sh_hc;
                    const double capp = static_cast<double>(honest_pc[pl]) * sh_hc;
                    const double t =
                        std::max(exp_noise::sc_2ll(leaf_g[cl], leaf_h[cl], sh_r, capl) +
                                     exp_noise::sc_2ll(leaf_g[cr], leaf_h[cr], sh_r, capr) -
                                     exp_noise::sc_2ll(honest_pg[pl], honest_ph[pl], sh_r, capp),
                                 0.0);
                    const double nul = std::max(sym.ug_phi[pl], 1e-30 * sym.brd_vref);
                    const double hle = exp_noise::sec_h(leaf_g[cl], leaf_h[cl], sh_r, capl);
                    const double hre = exp_noise::sec_h(leaf_g[cr], leaf_h[cr], sh_r, capr);
                    const double wl = hle * hre / std::max(hle + hre, 1e-30);
                    const double sgn =
                        (leaf_g[cr] / leaf_h[cr] - leaf_g[cl] / leaf_h[cl] >= 0.0) ? 1.0 : -1.0;
                    const double om = wl / nul;
                    st.c_tot += t / nul;
                    so_z += std::sqrt(om) * sgn * std::sqrt(t / nul);
                    s_om += om;
                    st.w_sum += wl;
                    w2_sum += wl * wl;
                    nu_sum += nul;
                    ++st.s_sp;
                }
                st.c_main = (st.s_sp > 1U) ? (so_z * so_z) / std::max(s_om, 1e-30 / sym.brd_vref)
                                           : st.c_tot;
                st.w_int = (st.s_sp > 1U)
                               ? std::max(st.w_sum - w2_sum / std::max(st.w_sum, 1e-30), 0.0)
                               : 0.0;
                st.nu_leaf = nu_sum / static_cast<double>(std::max<std::size_t>(st.s_sp, 1U));
                st.c_int = std::max(st.c_tot - st.c_main, 0.0);
                return st;
            };
            // The level's tau^2 of its main effect and of the interactions below it: the
            // prototype's q_d x excess evidence / information, or MITER_EXP_BRD=sbtau's smooth
            // Strawderman-Berger form (exp_sb::sb_tau2, Gemini fix A3).
            const auto lv_tau = [&](const LvStat& st, double q, double& tm2, double& ti2) {
                const bool has_int = st.s_sp > 1U && st.w_int > 1e-12;
                if (sym.brd.sbtau) {
                    tm2 = exp_sb::sb_tau2(st.c_main, 1.0, q, st.nu_leaf, st.w_sum);
                    ti2 = has_int ? exp_sb::sb_tau2(st.c_int, static_cast<double>(st.s_sp - 1U), q,
                                                    st.nu_leaf, 2.0 * st.w_int)
                                  : 0.0;
                    return;
                }
                const double e_main = std::max(st.c_main - 1.0, 0.0) * st.nu_leaf;
                const double e_int =
                    (st.s_sp > 1U)
                        ? std::max(st.c_int - static_cast<double>(st.s_sp - 1U), 0.0) * st.nu_leaf
                        : 0.0;
                tm2 = q * e_main / std::max(st.w_sum, 1e-12);
                ti2 = has_int ? q * e_int / std::max(2.0 * st.w_int, 1e-12) : 0.0;
            };
            const LvStat lst = lv_stat(0U, n_leaves);
            if (pair_seeded) {
                // The seeded split's own U from its per-leaf evidence (the prototype's lp_fam_p).
                const double lp_all = exp_a1::log_chi2_sf(static_cast<double>(lst.s_sp), lst.c_tot);
                const double lp_fam =
                    (lst.s_sp > 1U)
                        ? std::min(0.0, std::min(exp_a1::log_chi2_sf(1.0, lst.c_main), lp_all) +
                                            detm::log_det(2.0))
                        : lp_all;
                wy_qd = exp_brd::sbb_q(-lp_fam, wy_mbar);
                wy_devd = -lp_fam - wy_nullbar;
            }
            double fb_q = wy_qd; // MITER_EXP_FABLE qpow / qfloor: the q used in the variances only
            {
                const exp_fable::Cfg& fb = exp_fable::cfg();
                if (fb.on && (fb.qfloor > 0.0 || fb.qpow != 1.0)) {
                    fb_q = std::max(std::pow(std::max(wy_qd, 0.0), fb.qpow), fb.qfloor);
                }
            }
            lv_tau(lst, fb_q, wy_tm2[d], wy_ti2[d]);
            if (exp_v41::cfg().ti_set) { // MITER_EXP_V41=ti=X (research)
                wy_ti2[d] *= exp_v41::cfg().ti;
            }
            if (const char* tl = std::getenv("MITER_V41_TILOG"); // NOLINT(concurrency-mt-unsafe)
                tl != nullptr && *tl != '\0' && !shexbp_fit) {
                // research log: one line per fitted level (tree, level, split parents, c_tot,
                // c_main, c_int, q, tau_main^2, tau_int^2, nu, w_sum, w_int)
                std::FILE* fh = std::fopen(tl, "a"); // NOLINT(cppcoreguidelines-owning-memory)
                if (fh != nullptr) {
                    (void)std::fprintf(fh, "%zu %zu %zu %.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n",
                                       tree_index, d, lst.s_sp, lst.c_tot, lst.c_main, lst.c_int,
                                       fb_q, wy_tm2[d], wy_ti2[d], lst.nu_leaf, lst.w_sum,
                                       lst.w_int);
                    (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
                }
            }
            if (shexbp_fit) {
                // MITER_EXP_BRD=shexbp: each class's own tau^2 from its own cells (Gemini's
                // per-channel A3; the level's q_d is shared, its evidence and information not).
                const std::size_t per = n_leaves / mck;
                for (std::size_t k = 0; k < mck; ++k) {
                    lv_tau(lv_stat(k * per, (k + 1U) * per), wy_qd, wy_tm2_k[k][d], wy_ti2_k[k][d]);
                }
            }
            wy_dev[d] = wy_devd;
            wy_q[d] = wy_qd;
            wy_cum += wy_devd;
            if (d == 0U || wy_cum > wy_best_cum) {
                wy_best_cum = wy_cum;
                wy_streak = 0;
            } else {
                ++wy_streak;
            }
            // MITER_EXP_BRD=raw: no lookahead stop (the fit's depth is grown in full).
            if (wy_streak >= exp_brd::kLookahead && !pair_seeded && !raw_fit) {
                if (wy_grown21 == 0U) {
                    wy_grown21 = d + 1U;
                }
                if (!sym.brd.ebdq || d + 1U >= wy_khat) {
                    break;
                }
            }
            if (raw_fit && sym.mcr6_tree && exp_v41::cfg().mckl && wy_streak >= exp_brd::kLookahead) {
                break; // v41 mckl (research): V21's lookahead stop inside the fit's depth cap
            }
        }
    }

    sym.ug_pq_active = false;
    sym.ug_leaf_q = nullptr;

    // MITER_EXP_B2: keep the depth K that maximises the summed gain of the kept levels,
    // sum_{j < K} D_j (ties to the shallower depth): a weak level stays when a strong one below it
    // pays for it. A removed level's leaves merge into their parents (G, H and counts summed).
    if (b2 > 0 && actual_depth > 0U) {
        const std::size_t grown = actual_depth;
        std::size_t keep = b2_keep_depth(b2_gain.data(), grown);
        if (b2 == 3) { // B2-SF keeps MAXT's floor: levels below it are never judged
            keep = std::max(keep, std::min(grown, static_cast<std::size_t>(sym.maxt.floor)));
        }
        if (keep < grown) {
            const std::size_t shift = grown - keep;
            for (std::size_t t = 0; t < n_root; ++t) {
                leaf_ids[t] = static_cast<LeafId>(leaf_ids[t] >> shift);
            }
            const std::size_t n_keep = mck << keep;
            const std::size_t per = std::size_t{1} << shift;
            for (std::size_t l = 0; l < n_keep; ++l) {
                double sg = 0.0;
                double sh = 0.0;
                std::int32_t sc = 0;
                for (std::size_t j = l * per; j < (l + 1U) * per; ++j) {
                    sg += leaf_g[j];
                    sh += leaf_h[j];
                    sc += leaf_c[j];
                }
                leaf_g[l] = sg;
                leaf_h[l] = sh;
                leaf_c[l] = sc;
            }
            actual_depth = keep;
        }
        if (!sym.u2.b2_log.empty()) {
            // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
            std::FILE* fh = std::fopen(sym.u2.b2_log.c_str(), "a");
            if (fh != nullptr) {
                (void)std::fprintf(fh, "b2 tree=%zu n_root=%zu grown=%zu kept=%zu", tree_index,
                                   n_root, grown, keep);
                for (std::size_t d = 0; d < grown; ++d) {
                    (void)std::fprintf(fh, " %.6g", b2_gain[d]);
                }
                (void)std::fprintf(fh, "\n");
                (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
            }
        }
    }

    // MITER_EXP_BRD=wy: keep the prefix with the largest cumulative net evidence among the levels
    // V21's lookahead grew; ebdq: a tree with no net evidence keeps K_hat levels, and an
    // evidence-backed one votes its posterior expected number of real levels. Removed levels'
    // leaves merge into their parents, as B2's.
    if (wy_fit && actual_depth > 0U) {
        const std::size_t grown = actual_depth;
        const std::size_t g21 = (wy_grown21 > 0U) ? std::min(wy_grown21, grown) : grown;
        double best_ev = 0.0;
        std::size_t keep = exp_brd::keep_prefix(wy_dev.data(), g21, best_ev);
        if (sym.brd.ebdq && !raw_fit) {
            if (best_ev > 0.0) {
                double vote = 0.0;
                for (std::size_t d = 0; d < keep; ++d) {
                    vote += wy_q[d];
                }
                sym.brd_votes.push_back(vote);
                if (sym.brd.ebdqw) { // y_{t,k} = q_{t,k} 1(keep >= k), k = 2..8 (1-based levels)
                    for (std::size_t k = 2U; k <= std::min<std::size_t>(keep, 8U); ++k) {
                        sym.brd_wsum[k - 2U] += wy_q[k - 1U];
                    }
                    ++sym.brd_wn;
                }
            } else {
                keep = std::max<std::size_t>(1U, std::min(wy_khat, grown));
            }
        }
        if (raw_fit) {
            keep = grown; // MITER_EXP_BRD=raw: every grown level is kept
            if (sym.mcr6_tree && exp_v41::cfg().mckp) {
                // v41 mckp (research): a multiclass tree keeps the prefix of its grown levels with
                // the largest cumulative net evidence (per-tree pruning; at least the root level).
                double ev = 0.0;
                if (exp_v41::cfg().mckpe) {
                    // pooled over trees: running mean of each level's net evidence with the
                    // boosting step's weight (horizon 1 / lr trees); the first tree starts it
                    auto& em = sym.v41_dev_ema;
                    if (em.size() < grown) {
                        em.resize(grown, 0.0);
                    }
                    const double a = (sym.v41_dev_n == 0U) ? 1.0 : params.learning_rate;
                    for (std::size_t d = 0; d < grown; ++d) {
                        em[d] = (1.0 - a) * em[d] + a * wy_dev[d];
                    }
                    ++sym.v41_dev_n;
                    keep = exp_brd::keep_prefix(em.data(), grown, ev);
                } else {
                    keep = exp_brd::keep_prefix(wy_dev.data(), grown, ev);
                }
            }
        }
        if (keep < grown) {
            const std::size_t shift = grown - keep;
            for (std::size_t t = 0; t < n_root; ++t) {
                leaf_ids[t] = static_cast<LeafId>(leaf_ids[t] >> shift);
            }
            const std::size_t n_keep = mck << keep;
            const std::size_t per = std::size_t{1} << shift;
            for (std::size_t l = 0; l < n_keep; ++l) {
                double sg = 0.0;
                double sh = 0.0;
                std::int32_t sc = 0;
                for (std::size_t j = l * per; j < (l + 1U) * per; ++j) {
                    sg += leaf_g[j];
                    sh += leaf_h[j];
                    sc += leaf_c[j];
                }
                leaf_g[l] = sg;
                leaf_h[l] = sh;
                leaf_c[l] = sc;
            }
            actual_depth = keep;
        }
        if (!in_cal && grown > 0U) { // MITER_EXP_FABLE bbq (read by the booster; no effect unset)
            double fq = 0.0;
            for (std::size_t d = 0; d < grown; ++d) {
                fq += wy_q[d];
            }
            sym.fable_q = fq / static_cast<double>(grown);
        }
        const char* tl = std::getenv("MITER_EXP_BRD_TREE_LOG"); // NOLINT(concurrency-mt-unsafe)
        if (tl != nullptr && *tl != '\0') {
            std::FILE* fh = std::fopen(tl, "a"); // NOLINT(cppcoreguidelines-owning-memory)
            if (fh != nullptr) {
                (void)std::fprintf(
                    fh, "brd_tree stream=%zu tree=%zu grown=%zu g21=%zu kept=%zu khat=%zu ev=%.4g",
                    sym.maxt_stream, tree_index, grown, g21, actual_depth, wy_khat, best_ev);
                for (std::size_t d = 0; d < grown; ++d) {
                    (void)std::fprintf(fh, " %.3g/%.3g%s", wy_dev[d], wy_q[d],
                                       (wy_pairf[d] == 2)   ? "/P"
                                       : (wy_pairf[d] == 1) ? "/s"
                                                            : "");
                }
                (void)std::fprintf(fh, "\n");
                (void)std::fclose(fh); // NOLINT(cppcoreguidelines-owning-memory)
            }
        }
    }

    // MITER_EXP_MCR6: the kept levels' q_d and binary-categorical winners (exp_mcr6::tree_leaves).
    if (sym.mcr6_tree && !in_cal) {
        sym.mcr6_q.assign(actual_depth, 0.0);
        sym.mcr6_bincat.assign(actual_depth, 0);
        for (std::size_t d = 0U; d < actual_depth; ++d) {
            sym.mcr6_q[d] = wy_fit ? wy_q[d] : 1.0;
            const SymSplitChoice& sp = level_splits[d];
            sym.mcr6_bincat[d] =
                (sp.kind == NodeKind::Categorical && sp.cat.feature < ds.n_features() &&
                 ds.feature_kinds()[sp.cat.feature] == FeatureKind::Categorical &&
                 ds.cat_encoder(sp.cat.feature).categories.size() <= 2U)
                    ? 1
                    : 0;
        }
    }

    // MITER_EXP_FAST=pairgate: update backoff state once per real tree.
    if (exp_fast::cfg().pairgate && !in_cal && !sym.raw_probe) {
        if (pair_skip_this_tree) {
            if (sym.pair_skip_left > 0U) {
                --sym.pair_skip_left;
            }
        } else if (pair_tried_this_tree) {
            if (pair_hit_this_tree) {
                sym.pair_miss_streak = 0U;
                sym.pair_skip_left = 0U;
            } else {
                ++sym.pair_miss_streak;
                if (sym.pair_miss_streak >= 3U) {
                    const std::size_t sh = std::min<std::size_t>(5U, (sym.pair_miss_streak - 3U) / 2U);
                    sym.pair_skip_left = std::min<std::size_t>(32U, std::size_t{1} << sh) - 1U;
                }
            }
        }
    }
    // MITER_EXP_FAST=oblsmart: update past-tree cumulative feature gain AFTER tree completes.
    if (exp_fast::cfg().oblsmart && !in_cal && !sym.raw_probe && !sym.obl_feat_gain.empty()) {
        const auto& elig = ws.oblique.eligible_features;
        for (std::size_t d = 0U; d < actual_depth; ++d) {
            const SymSplitChoice& sp = level_splits[d];
            const double g_add = std::max(sp.gain, 0.0);
            if (sp.kind == NodeKind::Axis) {
                for (std::size_t e = 0; e < elig.size(); ++e) {
                    if (elig[e] == sp.axis.feature && e < sym.obl_feat_gain.size()) {
                        sym.obl_feat_gain[e] += g_add;
                        break;
                    }
                }
            } else if (sp.kind == NodeKind::Oblique && sp.oblique.k > 0U) {
                const double share = g_add / static_cast<double>(sp.oblique.k);
                for (std::uint8_t q = 0; q < sp.oblique.k; ++q) {
                    const std::uint32_t ff = sp.oblique.features[q];
                    for (std::size_t e = 0; e < elig.size(); ++e) {
                        if (elig[e] == ff && e < sym.obl_feat_gain.size()) {
                            sym.obl_feat_gain[e] += share;
                            break;
                        }
                    }
                }
            }
        }
    }

    // MITER_EXP_OBLW=w: the kept levels' winners add to their features' history (not in shadows).
    if (!in_cal && (sym.oblw & 1) != 0) {
        for (std::size_t d = 0U; d < actual_depth; ++d) {
            const SymSplitChoice& sp = level_splits[d];
            if (sp.kind == NodeKind::Axis && sp.axis.feature < sym.oblw_score.size()) {
                sym.oblw_score[sp.axis.feature] += 1.0;
            } else if (sp.kind == NodeKind::Oblique && sp.oblique.k > 0U) {
                for (std::uint8_t q = 0; q < sp.oblique.k; ++q) {
                    if (sp.oblique.features[q] < sym.oblw_score.size()) {
                        sym.oblw_score[sp.oblique.features[q]] +=
                            1.0 / static_cast<double>(sp.oblique.k);
                    }
                }
            }
        }
    }

    if (b2_defer_ctr && allow_ctr) {
        std::vector<double>& gain = ctr_ctx->state->cat_split_gain;
        bool rebuild = false;
        for (std::size_t d = actual_depth; d < level_splits.size(); ++d) {
            const NodeKind k = level_splits[d].kind;
            rebuild = rebuild || k == NodeKind::Categorical || k == NodeKind::Ctr;
        }
        if (rebuild && gain.size() == b2_cat_gain_before.size()) {
            gain = b2_cat_gain_before;
            for (std::size_t d = 0U; d < actual_depth; ++d) {
                const SymSplitChoice& sp = level_splits[d];
                if (sp.kind == NodeKind::Categorical) {
                    if (sp.cat.feature < gain.size()) {
                        gain[sp.cat.feature] += sp.gain;
                    }
                } else if (sp.kind == NodeKind::Ctr) {
                    const auto& feats = sp.ctr.proj.cat_features;
                    for (const std::uint32_t f : feats) {
                        if (f < gain.size()) {
                            gain[f] += sp.gain / static_cast<double>(feats.size());
                        }
                    }
                }
            }
        }
        for (std::size_t d = 0U; d < actual_depth; ++d) {
            SymSplitChoice& sp = level_splits[d];
            if (sp.kind == NodeKind::Ctr) {
                sp.ctr_id = ctr_ctx->state->register_ctr(sp.ctr.proj, sp.ctr.kind,
                                                         ctr_ctx->target_id, sp.ctr.prior_id,
                                                         sp.ctr.prior_value, *ctr_ctx->model);
            }
        }
    }

    // honest_min_depth: leaf values on all rows.
    if (honest) {
        const std::size_t n_lv = mck << actual_depth;
        std::fill_n(leaf_g.data(), n_lv, 0.0);
        std::fill_n(leaf_h.data(), n_lv, 0.0);
        std::fill_n(leaf_c.data(), n_lv, 0);
        for (std::size_t t = 0; t < n_root; ++t) {
            const LeafId l = leaf_ids[t];
            leaf_g[l] += static_cast<double>(g_exact[t]);
            leaf_h[l] += static_cast<double>(h_exact[t]);
            leaf_c[l] += 1;
        }
    }

    // The tree: one split per level (the oblivious form), or the complete binary tree of depth
    // actual_depth with each level's split copied into its 2^d nodes (the full form).
    const std::size_t n_final_leaves = std::size_t{1} << actual_depth;
    // MITER_EXP_MC=shex: the statistics below run over the (class, leaf) cells; the tree stores
    // class 0's values, which the booster replaces with its K Newton leaf vectors.
    const std::size_t n_stat_leaves = mck << actual_depth;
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
                    if (ob.nan_fill) { // MITER_EXP_BRD=oblnan0
                        nd.oblique_nan_fill = true;
                        for (std::uint8_t q = 0; q < ob.k; ++q) {
                            nd.oblique_fill[q] = ob.fill[q];
                        }
                    }
                    if (ob.fine) { // MITER_EXP_BRD=oblfine
                        nd.oblique_fine = true;
                        nd.oblique_threshold_i64 = ob.threshold;
                    } else {
                        nd.threshold_i32 = static_cast<std::int32_t>(ob.threshold);
                    }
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
        const std::size_t L = n_stat_leaves;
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
        std::fill_n(leaf_g.data(), L, 0.0);
        std::fill_n(leaf_h.data(), L, 0.0);
        for (std::size_t c = 0; c < n_chunks; ++c) {
            for (std::size_t l = 0; l < L; ++l) {
                leaf_g[l] += sym.chunk_leaf_g[c * L + l];
                leaf_h[l] += sym.chunk_leaf_h[c * L + l];
            }
        }
    }

    // MITER_EXP_A2: Q = sum of g^2 per final leaf over the rows whose g the leaf value sums (all
    // rows when honest; MITER_EXP_QHIST cannot be combined, so g_exact is that g). Serial, in row
    // order: thread-count independent.
    const int a2 = sym.a2;
    LeafBuf<double> leaf_q2(leaf_buf_n(tree_cells));
    // MITER_EXP_UGAIN=pq: A2's Q is the final leaf's pooled noise H * phi_l (the Smyth fit over
    // the final leaves, from the same rows as the leaf values); LOO_F's leave-one-out Q drops the
    // row's own h_i * phi_l.
    const bool a2_pq = a2 > 0 && ug_mode == 3;
    // MITER_EXP_SMALLH=eb (needs UGAIN=pq): the same Smyth fit gives each leaf's phi_l for the
    // pooled leaf prior; its ridge phi_l / tau^2 replaces A2's factor (exp_noise::leaf_tau2).
    const bool sh_eb = sym.smallh_eb && !in_cal;
    LeafBuf<double> a2_phi(leaf_buf_n(tree_cells));
    LeafBuf<double> eb_lam(leaf_buf_n(tree_cells));
    // MITER_EXP_BRD=phi: one raw-unit phi, so Q = H phi with the raw H (UgNoise::q_raw_h).
    const bool brd_qraw = sym.brd.phi && sym.brd_u_ratio > 0.0;
    // A2's Q and phi are read by the leaf values below only when no one overwrites them: under
    // BRD bp (bp_fit below) every leaf value is bp's (and LOO_F is off), under MCR6 the booster
    // replaces the grower's leaves; then only step_stats and SMALLH=eb read them.
    const bool a2_dead = !sym.step_stats && !sh_eb &&
                         ((wy_fit && sym.brd.bp && mck == 1U) || sym.mcr6_tree);
    if ((a2 > 0 || sym.step_stats || sh_eb) && !a2_dead) {
        for (std::size_t t = 0; t < n_root; ++t) {
            const auto gv = static_cast<double>(g_exact[t]);
            leaf_q2[leaf_ids[t]] += gv * gv;
        }
        if (a2_pq || sh_eb) {
            LeafBuf<double> cnt(leaf_buf_n(tree_cells));
            for (std::size_t l = 0; l < n_stat_leaves; ++l) {
                cnt[l] = static_cast<double>(leaf_c[l]);
            }
            if (brd_qraw) {
                // MITER_EXP_BRD=phi: the final leaves' one phi (exp_noise::eb_var_phi).
                const double ph = exp_noise::eb_var_phi(n_root, g_exact, h_exact, leaf_ids, nullptr,
                                                        n_stat_leaves, sym.brd_u_ratio, 2.0);
                std::fill_n(a2_phi.data(), n_stat_leaves, ph);
            } else {
                (void)exp_noise::fit_level(n_stat_leaves, cnt, leaf_g, leaf_h, leaf_q2, a2_phi,
                                           sh_r, sh_hc);
            }
            LeafBuf<double> hs(leaf_buf_n(tree_cells));
            for (std::size_t l = 0; l < n_stat_leaves; ++l) {
                hs[l] = exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r, cnt[l] * sh_hc);
                leaf_q2[l] = (brd_qraw ? leaf_h[l] : hs[l]) * a2_phi[l]; // BRD phi: raw H
            }
            if (sh_eb) {
                const double tau2 = exp_noise::leaf_tau2(n_stat_leaves, cnt, leaf_g, hs, a2_phi);
                for (std::size_t l = 0; l < n_stat_leaves; ++l) {
                    eb_lam[l] = exp_noise::eb_lambda(a2_phi[l], tau2);
                }
            }
        }
    }

    if (sym.step_stats) {
        // MITER_EXP_STEP: the tree's debiased (signal) and plain gain scores, in leaf order.
        double sig = 0.0;
        double tot = 0.0;
        for (std::size_t l = 0; l < n_stat_leaves; ++l) {
            const double denom = exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r,
                                                  static_cast<double>(leaf_c[l]) * sh_hc) +
                                 lam;
            if (leaf_c[l] > 0 && denom > 0.0) {
                const double g2 = leaf_g[l] * leaf_g[l];
                sig += (g2 - leaf_q2[l]) / denom;
                tot += g2 / denom;
            }
        }
        sym.step_sig = sig;
        sym.step_tot = tot;
    }

    LeafBuf<double> leaf_vals(leaf_buf_n(tree_cells));
    const double lr = params.learning_rate;
    // MITER_EXP_BRD=bp (BRD v2.1 stage 6): the leaves are one Gaussian posterior over the kept
    // levels (exp_brd::tree_posterior: root, main effects, interactions, one-row Jeffreys prior),
    // then each classification leaf is the exact 1-D MAP of its rows' log-likelihood under that
    // prior (binary: Bernoulli; class k of softmax: Bernoulli on F_k - logsumexp of the others,
    // in miter's hessian 2p(1-p): pm x 2 and pp phi / 2, the step / 2). Replaces lambda, A2 and
    // SMALLH's leaf (lambda stays in the split search).
    // MITER_EXP_BRD=shexbp: under shex the same posterior per class on its block of cells (class k:
    // cells k 2^K .. (k + 1) 2^K - 1, its own tau^2), the softmax MAP of class k; the booster
    // reads the cells' values (sym.bp_cell_vals). Without shexbp, shex keeps the booster's leaves.
    const bool bp_fit = wy_fit && sym.brd.bp && mck == 1U && !sym.mcr6_tree;
    LeafBuf<double> bp_vals(leaf_buf_n(tree_cells));
    sym.bp_cell_vals.clear();
    if (bp_fit || shexbp_fit) {
        const std::size_t L = n_stat_leaves;
        const std::size_t K = actual_depth;
        const std::size_t per = n_stat_leaves / mck; // 2^K cells per class (L when mck = 1)
        LeafBuf<double> cnt(leaf_buf_n(tree_cells));
        LeafBuf<double> qq(leaf_buf_n(tree_cells));
        LeafBuf<double> phi_f(leaf_buf_n(tree_cells));
        LeafBuf<double> heff(leaf_buf_n(tree_cells));
        // qq (sum of g^2 per leaf) feeds the Smyth fit below; with BRD phi or ksmyth only the
        // noise-free-leaf floor reads it, and only when a leaf has phi <= 0 (computed there).
        const bool qq_fit = !((sym.brd.phi && sym.brd_u_ratio > 0.0) ||
                              (sym.brd.ksmyth && sym.brd_reg));
        const auto qq_sums = [&] {
            for (std::size_t t = 0; t < n_root; ++t) {
                const auto gv = static_cast<double>(g_exact[t]);
                qq[leaf_ids[t]] += gv * gv;
            }
        };
        if (qq_fit) {
            qq_sums();
        }
        for (std::size_t l = 0; l < L; ++l) {
            cnt[l] = static_cast<double>(leaf_c[l]);
            heff[l] = exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r, cnt[l] * sh_hc);
        }
        if (sym.brd.phi && sym.brd_u_ratio > 0.0) {
            const double ph = exp_noise::eb_var_phi(n_root, g_exact, h_exact, leaf_ids, nullptr, L,
                                                    sym.brd_u_ratio, 2.0);
            std::fill_n(phi_f.data(), L, ph);
        } else if (sym.brd.ksmyth && sym.brd_reg) {
            LeafBuf<exp_brd::KsLeaf> ks(leaf_buf_n(tree_cells)); // MITER_EXP_BRD=ksmyth: phi_final
            ks_leaf_sums(L, n_root, g_exact, h_exact, leaf_ids, nullptr, ks);
            (void)exp_brd::ksmyth_fit(L, ks, phi_f);
        } else {
            (void)exp_noise::fit_level(L, cnt, leaf_g, leaf_h, qq, phi_f, sh_r, sh_hc);
        }
        if (sym.brd.deff && K >= 1U) {
            // MITER_EXP_BRD=deff: the final leaves' phi times their design effect (K >= 1).
            const double de = deff_of_level(ds, sym.deff_part, n_root, mck, rows, is_contiguous,
                                            g_exact, h_exact, leaf_ids, nullptr, L);
            for (std::size_t l = 0; l < L; ++l) {
                phi_f[l] *= de;
            }
        }
        // A noise-free leaf (every row's gradient equals the leaf mean's, e.g. a deterministic
        // regression target: ksmyth / Smyth then give phi = 0) is data the posterior must follow,
        // not a leaf without data: tree_posterior drops leaves with phi <= 0, and with all leaves
        // noise-free every leaf became 0 (constant model). Such a leaf gets the tiny floor
        // 1e-12 x the tree's raw scale sum g^2 / sum h (precision ~1e12: the leaf is its own mean).
        // Leaves with phi > 0 are untouched (bit-identical fits).
        bool zero_phi = false;
        for (std::size_t l = 0; l < L; ++l) {
            zero_phi = zero_phi || (!(phi_f[l] > 0.0) && leaf_c[l] > 0 && leaf_h[l] > 0.0);
        }
        if (zero_phi) {
            if (!qq_fit) {
                qq_sums();
            }
            double q_all = 0.0;
            double h_all = 0.0;
            for (std::size_t l = 0; l < L; ++l) {
                q_all += qq[l];
                h_all += (leaf_c[l] > 0 && leaf_h[l] > 0.0) ? leaf_h[l] : 0.0;
            }
            const double phi_floor = (h_all > 0.0) ? 1e-12 * q_all / h_all : 0.0;
            for (std::size_t l = 0; l < L; ++l) {
                if (!(phi_f[l] > 0.0) && leaf_c[l] > 0 && leaf_h[l] > 0.0 && phi_floor > 0.0 &&
                    std::isfinite(phi_floor)) {
                    phi_f[l] = phi_floor;
                }
            }
        }
        LeafBuf<double> pm(leaf_buf_n(tree_cells));
        LeafBuf<double> pp(leaf_buf_n(tree_cells));
        LeafBuf<double> post(leaf_buf_n(tree_cells));
        for (std::size_t k = 0; k < mck; ++k) {
            const std::size_t o = k * per;
            const double r2 = shexbp_fit ? wy_tau_root2_k[k] : wy_tau_root2;
            const double* tm = shexbp_fit ? wy_tm2_k[k].data() : wy_tm2.data();
            const double* ti = shexbp_fit ? wy_ti2_k[k].data() : wy_ti2.data();
            if (K == 0U && !(r2 > 0.0)) {
                std::fill_n(pp.data() + o, per, std::numeric_limits<double>::infinity());
            } else {
                const double c_unit_eff =
                    exp_fable::cfg().cunit * (exp_stat_hp::cfg().on ? exp_stat_hp::cfg().cunit : 1.0);
                exp_brd::tree_posterior(K, leaf_g.data() + o, leaf_h.data() + o, heff.data() + o,
                                        phi_f.data() + o, cnt.data() + o, sym.brd_lunit,
                                        c_unit_eff, r2, tm, ti, pm.data() + o,
                                        pp.data() + o, post.data() + o, 0, sym.brd_vref,
                                        exp_fast::cfg().lunit_local && sym.brd_obj == 1);
            }
        }
        const int obj = (train_scores != nullptr || sym.brd_obj == 2) ? sym.brd_obj : 0;
        if (obj == 0) {
            if (sym.brd.hub && sym.brd_reg) {
                // MITER_EXP_BRD=hub (R6 REG.hub, SPEC_CPP.md "Scalar depth and boosting"): one
                // Huber step from the posterior mean a, tau_l = sqrt(2 phi_l log1p(count_l)), e =
                // -g - a; a += sum(clip(e, +-tau) - e) / (count + phi pp) for finite pp, phi > 0
                // and nonempty leaves. Serial sums in row order.
                LeafBuf<double> tot(leaf_buf_n(tree_cells));
                LeafBuf<double> tau(leaf_buf_n(tree_cells));
                for (std::size_t l = 0; l < L; ++l) {
                    tau[l] =
                        std::sqrt(2.0 * std::max(phi_f[l], 0.0) * exp_noise::log1p_det(cnt[l]));
                }
                // Sample weights (squared loss: g = w (F - y), h = w): the row's residual is
                // -g / h, its precision w / phi (phi per unit weight), so its clip is tau / sqrt(w)
                // and the step is sum w (clip(e) - e) / (sum w + phi pp). The unweighted form above
                // mixed w (F - y) with the residual-scale a and counted rows: uniform weights 10
                // blew the fit up (V4 triage, notes/bug_triage_v4/weights_blowup.py). Unweighted
                // fits keep the original loop (h = 1).
                const bool hub_w = sym.brd_w != nullptr;
                LeafBuf<double> hsum(leaf_buf_n(tree_cells));
                for (std::size_t t = 0; t < n_root; ++t) {
                    const LeafId l = leaf_ids[t];
                    if (!hub_w) {
                        const double e = -static_cast<double>(g_exact[t]) - post[l];
                        tot[l] += std::clamp(e, -tau[l], tau[l]) - e;
                        continue;
                    }
                    const auto ht = static_cast<double>(h_exact[t]);
                    if (!(ht > 0.0)) {
                        continue;
                    }
                    const double e = -static_cast<double>(g_exact[t]) / ht - post[l];
                    const double tt = tau[l] / std::sqrt(ht);
                    tot[l] += ht * (std::clamp(e, -tt, tt) - e);
                    hsum[l] += ht;
                }
                for (std::size_t l = 0; l < L; ++l) {
                    const double info = hub_w ? hsum[l] : cnt[l];
                    if (std::isfinite(pp[l]) && cnt[l] > 0.0 && info > 0.0 && phi_f[l] > 0.0) {
                        post[l] += tot[l] / (info + phi_f[l] * pp[l]);
                    }
                }
            }
            for (std::size_t l = 0; l < L; ++l) {
                bp_vals[l] = (leaf_c[l] > 0) ? lr * post[l] : 0.0;
            }
        } else {
            // Rows grouped by leaf (counting order), then one safeguarded Newton solve per leaf.
            LeafBuf<std::size_t> start(leaf_buf_n(tree_cells));
            for (std::size_t t = 0; t < n_root; ++t) {
                ++start[leaf_ids[t] + 1U];
            }
            for (std::size_t l = 0; l < L; ++l) {
                start[l + 1U] += start[l];
            }
            std::vector<double> fo(n_root);
            std::vector<double> yo(n_root);
            std::vector<double> wo(sym.brd_w != nullptr ? n_root : 0U);
            LeafBuf<std::size_t> pos(leaf_buf_n(tree_cells));
            std::copy_n(&start[0], L, &pos[0]);
            const std::size_t nr = ds.n_rows();
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t r = is_contiguous ? t : rows[t];
                const std::size_t o = pos[leaf_ids[t]]++;
                // shexbp: the class of the position's cell block.
                const std::size_t kk = shexbp_fit ? leaf_ids[t] / per : sym.brd_k;
                if (obj == 1) {
                    fo[o] = train_scores[r];
                    yo[o] = sym.brd_y[r];
                } else {
                    double mx = -std::numeric_limits<double>::infinity();
                    for (std::size_t j = 0; j < sym.brd_K; ++j) {
                        if (j != kk) {
                            mx = std::max(mx, sym.brd_F[j * nr + r]);
                        }
                    }
                    double se = 0.0;
                    for (std::size_t j = 0; j < sym.brd_K; ++j) {
                        if (j != kk) {
                            se += detm::exp_det(sym.brd_F[j * nr + r] - mx);
                        }
                    }
                    fo[o] = sym.brd_F[kk * nr + r] - (mx + detm::log_det(se));
                    yo[o] = (static_cast<std::size_t>(sym.brd_y[r]) == kk) ? 1.0 : 0.0;
                }
                if (!wo.empty()) {
                    wo[o] = sym.brd_w[r];
                }
            }
            // The prior in the MAP's Bernoulli scale uses the engine's hessian factor alpha (h =
            // 2p(1-p)); the step is the prototype's Friedman factor alpha_K = K / (K - 1)
            // (sim_brd_v21.py: (lr / alpha_K) * MAP), i.e. 2 (K - 1) / K times the engine's Newton
            // scale. The prototype's centring of the K class updates is a no-op for softmax.
            const double alpha = (obj == 2) ? 2.0 : 1.0;
            const double kk_d = static_cast<double>(sym.brd_K);
            const double alpha_step = (obj == 2 && sym.brd_K > 1U) ? kk_d / (kk_d - 1.0) : alpha;
            exp_prof::ScopedTimer prof_bp(exp_prof::global().leaf_bp_newton_ns);
            for (std::size_t l = 0; l < L; ++l) {
                if (leaf_c[l] <= 0) {
                    continue;
                }
                if (!std::isfinite(pp[l])) {
                    bp_vals[l] = lr * (alpha / alpha_step) * post[l];
                    continue;
                }
                if (exp_prof::enabled()) {
                    exp_prof::global().bp_newton_leaves.fetch_add(1U, std::memory_order_relaxed);
                }
                const std::size_t a = start[l];
                const std::size_t m = start[l + 1U] - a;
                const double v = exp_brd::bernoulli_map(m, fo.data() + a, yo.data() + a,
                                                        wo.empty() ? nullptr : wo.data() + a,
                                                        alpha * pm[l], phi_f[l] * pp[l] / alpha);
                bp_vals[l] = (lr / alpha_step) * v;
            }
        }
        if (shexbp_fit) {
            sym.bp_cell_vals.assign(bp_vals.data(), bp_vals.data() + L);
        }
    }
    for (std::size_t l = 0; l < n_final_leaves; ++l) {
        // MITER_EXP_SMALLH: -G / (H~ + lambda), the trust-region step (exp_noise::sec_h).
        // SMALLH=eb: + phi_l / tau^2 (inf: the leaf is 0), in place of A2's factor.
        const double denom =
            exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r, static_cast<double>(leaf_c[l]) * sh_hc) +
            lam + eb_lam[l];
        double val = (leaf_c[l] > 0 && denom > 0.0 && std::isfinite(denom))
                         ? (lr * (-leaf_g[l] / denom))
                         : 0.0;
        if (a2 > 0 && val != 0.0 && !sh_eb) {
            val = lr * ((-leaf_g[l] / denom) * a2_leaf_factor(a2, leaf_g[l], leaf_q2[l]));
        }
        if (bp_fit) {
            val = bp_vals[l];
        }
        leaf_vals[l] = val;
        if (!compact) {
            Node& ln = tree.nodes[(n_final_leaves - 1U) + l];
            ln.kind = NodeKind::Leaf;
            ln.leaf_value = val;
        }
    }
    if (compact) {
        tree.leaf_values.assign(leaf_vals.data(), leaf_vals.data() + n_final_leaves);
    }

    const bool loo = sym.loo_f && !bp_fit; // MITER_EXP_BRD=bp: the stored leaves move every row
    if (train_scores != nullptr && loo) {
        // MITER_EXP_LOO_F: each training row moves by its leave-one-out leaf value,
        // -lr (G_l - g_i) / (H_l - h_i + lambda), with G_l, H_l the leaf's sums over all rows (the
        // same sums as the stored leaf value); with MITER_EXP_A2 times the leave-one-out factor
        // a2_leaf_factor(G_l - g_i, Q_l - g_i^2). The model's leaves are unchanged. Per row, no
        // reduction: thread-count independent.
        for (std::size_t t = 0; t < n_root; ++t) {
            const LeafId l = leaf_ids[t];
            const auto gi = static_cast<double>(g_exact[t]);
            const double denom =
                exp_noise::sec_h(leaf_g[l] - gi, leaf_h[l] - static_cast<double>(h_exact[t]), sh_r,
                                 static_cast<double>(leaf_c[l] - 1) * sh_hc) +
                lam + eb_lam[l];
            double v = (leaf_c[l] > 0 && denom > 0.0 && std::isfinite(denom))
                           ? lr * (-(leaf_g[l] - gi) / denom)
                           : 0.0;
            if (a2 > 0 && v != 0.0 && !sh_eb) {
                const double hi = static_cast<double>(h_exact[t]);
                double q_loo = leaf_q2[l] - gi * gi;
                if (a2_pq) {
                    // SMALLH (sh_r > 0): the leave-one-out unit's own secant information.
                    q_loo = (sh_r > 0.0 && !brd_qraw)
                                ? exp_noise::sec_h(leaf_g[l] - gi, leaf_h[l] - hi, sh_r,
                                                   static_cast<double>(leaf_c[l] - 1) * sh_hc) *
                                      a2_phi[l]
                                : leaf_q2[l] - hi * a2_phi[l];
                }
                v = lr * ((-(leaf_g[l] - gi) / denom) * a2_leaf_factor(a2, leaf_g[l] - gi, q_loo));
            }
            train_scores[bagging ? rows[t] : t] += v;
        }
    }
    if (train_scores != nullptr) {
        // MITER_EXP_LOO_F: in-bag rows were moved above; out-of-bag rows use the normal leaves.
        if (!loo && !bagging) {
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
        }
        if (bagging) {
            if (!loo) {
                for (std::size_t t = 0; t < n_root; ++t) {
                    train_scores[rows[t]] += leaf_vals[leaf_ids[t]];
                }
            }
            if (oob_ctr_used) {
                // The booster finalizes the CTR tables after the tree, as without bagging.
                add_oob_scores_ordered_ctr(ds, tree, ws, actual_depth, leaf_vals, train_scores);
            } else if (!ws.oob_rows.empty()) {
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
                    allow_ctr ? &ws.feature_to_cat_idx : nullptr, ds.fine_codes(),
                    ds.n_fine_cols());
            }
        }
    }

    sym.ug_leaf_q = nullptr; // pointed at this call's leaf_q
    return tree;
}

} // namespace miter
