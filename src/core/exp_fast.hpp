#pragma once

// MITER_EXP_FAST (research switch, off by default; unset = bit-identical to v41_base).
// Comma-separated tokens:
//   all       enables catfast,pairfast,pairgate,oblpool,axisfast
//   catfast   exp_cat: skip dead comb_r, hoist lgamma_det, 12-pt GL, reuse (lp1,lp2),
//             thread-local ANOVA scratch, empty-leaf skip, 4-way grouped categorical histograms
//   pairfast  exp_pair: exact s_j^2=1 minority-bit active-list screen + exp_paircat scratch reuse,
//             row-packed (cat,cat), OpenMP under pairmt, active-list (num,cat)
//   pairgate  adaptive exponential backoff when pair_run(false) misses repeatedly on late trees
//   oblpool   per-tree binned oblique projection pool + 4-way hist & subtraction across levels,
//             plus MCR6 C-channel deduplication and direct strided obledge sampling
//   oblsmart  with oblpool: past-tree gain-guided half of oblique subspace for p_elig > 20
//   axisfast  NEON 2-lane log1p_det/sec_h specialized ug_skip_q scan, fused reg Q in HistBin::h,
//             prev_sets=1 when ug_skip_q, MCR6 oblique dedup, direct strided obledge sampling
//   rawfast   skip dead split searches at forced levels in raw_select, exact rank early-stop,
//             and safe pair tail skip
//   f32hist   12-byte HistBinF32 (float g, float h, int32 c) for axis/cat/oblpool histograms
//             + Pade [2/2] fast NEON sec_h for x <= 1.0
//   ctrfast   cached trend shrinkage & fast ug_skip_q scan in symmetric_ctr.cpp
//   pairfast2 single-pass fused (cat,cat) accumulation + 1-pass exp_pair::select_columns
//   rawb39    use B=39 (rank <= 2/40, same alpha=0.05) at all levels j >= 0 in raw_select
//   ctrfast2  compact max_stride f32 CTR histograms + flat prev/cur storage (L1-friendly)
//   rawcent   leaf-centered post-parent Newton residuals inside raw_select for j >= 1
//   ctrfix    auto CTR complexity when max_ctr_complexity==2 + remove double EB shrinkage
//   ctrfix_eb remove double EB shrinkage in CTR only (keep max_ctr_complexity as-is)
//   hsfix     exact unbiased Inv-chi2 posterior mean + preserved tau_int_hier in exp_brd.hpp
//   light     cross-platform SIMD (NEON/AVX2) + exact algorithmic speedups in fisher_depth,
//             mcr6_leaves, direct HistBinF32 scan, sparse-leaf skip, and wy_shadows a1_pen pruning
//   lunit_local local leaf Fisher unit prior in exp_brd::tree_posterior (binary only)
//   obl05     use whitening eps=0.05 instead of 1e-3 in exp_obl::code_weights
//   ctrcombo  raise CTR combo partner cap to 12 in symmetric_ctr.cpp
//   ctr3      allow 3-way CTR combinations when n >= 2000 (with ctrcombo)
//   rawj1     gentler alpha_j1=0.15 at level j==1 in raw_select (anti small-sample stump collapse)
//   turbo     enables all,rawfast,f32hist,ctrfast,pairfast2
//   turbo2    enables turbo,rawb39,ctrfast2
//   turbo3    enables turbo,ctrfast2,rawcent,light
//   notrend   disable ctr=trend even if set in MITER_EXP_EBCAT (for ablation)

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace miter::exp_fast {

struct Cfg {
    bool on = false;
    bool catfast = false;
    bool pairfast = false;
    bool pairgate = false;
    bool oblpool = false;
    bool oblr4 = false;
    bool oblsmart = false;
    bool axisfast = false;
    bool notrend = false;
    bool rawfast = false;
    bool f32hist = false;
    bool ctrfast = false;
    bool pairfast2 = false;
    bool rawb39 = false;
    bool ctrfast2 = false;
    bool rawcent = false;
    bool ctrfix = false;
    bool ctrfix_eb = false;
    bool hsfix = false;
    bool light = false;
    bool lunit_local = false;
    bool obl05 = false;
    bool ctrcombo = false;
    bool ctr3 = false;
    bool rawj1 = false;
};

inline Cfg parse() {
    Cfg c;
    const char* v = std::getenv("MITER_EXP_FAST"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return c;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (tok == "all") {
            c.on = true;
            c.catfast = true;
            c.pairfast = true;
            c.pairgate = true;
            c.oblpool = true;
            c.axisfast = true;
        } else if (tok == "turbo") {
            c.on = true;
            c.catfast = true;
            c.pairfast = true;
            c.pairgate = true;
            c.oblpool = true;
            c.axisfast = true;
            c.rawfast = true;
            c.f32hist = true;
            c.ctrfast = true;
            c.pairfast2 = true;
        } else if (tok == "turbo2") {
            c.on = true;
            c.catfast = true;
            c.pairfast = true;
            c.pairgate = true;
            c.oblpool = true;
            c.axisfast = true;
            c.rawfast = true;
            c.f32hist = true;
            c.ctrfast = true;
            c.pairfast2 = true;
            c.rawb39 = true;
            c.ctrfast2 = true;
        } else if (tok == "turbo3") {
            c.on = true;
            c.catfast = true;
            c.pairfast = true;
            c.pairgate = true;
            c.oblpool = true;
            c.axisfast = true;
            c.rawfast = true;
            c.f32hist = true;
            c.ctrfast = true;
            c.pairfast2 = true;
            c.ctrfast2 = true;
            c.rawcent = true;
            c.light = true;
        } else if (tok == "light") {
            c.on = true;
            c.light = true;
        } else if (tok == "lunit_local") {
            c.on = true;
            c.lunit_local = true;
        } else if (tok == "obl05") {
            c.on = true;
            c.obl05 = true;
        } else if (tok == "ctrcombo") {
            c.on = true;
            c.ctrcombo = true;
        } else if (tok == "ctr3") {
            c.on = true;
            c.ctr3 = true;
        } else if (tok == "rawj1") {
            c.on = true;
            c.rawj1 = true;
        } else if (tok == "rawb39") {
            c.on = true;
            c.rawb39 = true;
        } else if (tok == "ctrfast2") {
            c.on = true;
            c.ctrfast2 = true;
        } else if (tok == "rawcent") {
            c.on = true;
            c.rawcent = true;
        } else if (tok == "ctrfix") {
            c.on = true;
            c.ctrfix = true;
        } else if (tok == "ctrfix_eb") {
            c.on = true;
            c.ctrfix_eb = true;
        } else if (tok == "hsfix") {
            c.on = true;
            c.hsfix = true;
        } else if (tok == "rawfast") {
            c.on = true;
            c.rawfast = true;
        } else if (tok == "f32hist") {
            c.on = true;
            c.f32hist = true;
        } else if (tok == "ctrfast") {
            c.on = true;
            c.ctrfast = true;
        } else if (tok == "pairfast2") {
            c.on = true;
            c.pairfast2 = true;
        } else if (tok == "catfast") {
            c.on = true;
            c.catfast = true;
        } else if (tok == "pairfast") {
            c.on = true;
            c.pairfast = true;
        } else if (tok == "pairgate") {
            c.on = true;
            c.pairgate = true;
        } else if (tok == "oblpool") {
            c.on = true;
            c.oblpool = true;
        } else if (tok == "oblr4") {
            c.on = true;
            c.oblpool = true;
            c.oblr4 = true;
        } else if (tok == "oblsmart") {
            c.on = true;
            c.oblsmart = true;
        } else if (tok == "axisfast") {
            c.on = true;
            c.axisfast = true;
        } else if (tok == "notrend") {
            c.on = true;
            c.notrend = true;
        } else if (!tok.empty()) {
            throw std::invalid_argument("MITER_EXP_FAST: unknown token " + tok);
        }
        pos = end + 1U;
    }
    return c;
}

inline const Cfg& cfg() {
    static const Cfg c = parse();
    return c;
}

} // namespace miter::exp_fast
