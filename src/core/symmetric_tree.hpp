#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/ctr.hpp"
#include "core/exp_brd.hpp"
#include "core/exp_deff.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_obl.hpp"
#include "core/exp_pair.hpp"
#include "core/histogram.hpp"
#include "core/leaf_id.hpp"
#include "core/oblique.hpp"
#include "data/dataset.hpp"
#include "util/aligned_buffer.hpp"

namespace miter {

struct TreeWorkspace;

struct CtrGrowContext {
    CtrTrainingState* state = nullptr;
    Model* model = nullptr;
    const double* target_y = nullptr;
    double prior = 0.0;
    const double* sample_weight = nullptr;
    std::uint32_t target_id = 0;
    bool is_unit_target = false;
    /// MITER_EXP_BRD=ctrbrd: the gradient falls as the TargetMean CTR rises (g = score - y of
    /// this target). False for the shared multiclass sketch (a random mix of the classes).
    bool sign_known = true;
    /// Selects the CTR permutation: perm = perm_seq % ctr_n_permutations. Unset: the tree index
    /// (one tree per round). Multiclass rounds hold K trees, so the booster sets it per round
    /// (audit 2026-12-05, CTR#2: with tree_index = t*K (+k), K a multiple of 4 used one
    /// permutation).
    static constexpr std::size_t kPermSeqTree = static_cast<std::size_t>(-1);
    std::size_t perm_seq = kPermSeqTree;
};

/// Default depth of symmetric trees when max_depth is -1, by the rows the trees are fit on
/// (n_fit): 5 below 5,000, 6 from 5,000 to below 20,000, 8 from 20,000 (DPC confirmation
/// 2026-12-06, notes depth_patience; never 7). An explicit max_depth always wins.
inline constexpr std::size_t kSymDepthRows6 = 5000U;
inline constexpr std::size_t kSymDepthRows8 = 20000U;
constexpr int default_symmetric_depth(std::size_t n_fit) noexcept {
    return n_fit < kSymDepthRows6 ? 5 : (n_fit < kSymDepthRows8 ? 6 : 8);
}

struct SymmetricWorkspace {
    std::size_t max_depth = 0;
    // MITER_EXP_MC=shex (core/exp_mc.hpp): K > 1 when the grower runs on K stacked class copies of
    // the rows (set by the booster before prepare; 1 = the usual single-gradient grower). The
    // level's (class, leaf) cells are K << d; every leaf- and row-sized buffer below is K times
    // larger.
    std::size_t mc_k = 1;
    std::size_t max_level_leaves = 0; // mc_k << (max_depth - 1)
    std::size_t max_prev_leaves = 0;  // max_level_leaves / 2
    std::size_t prev_axis_total_bins = 0;
    bool use_axis_sub = false;
    bool compact_trees = false; // store the trees in the oblivious form (compact_trees_enabled)
    std::size_t max_threads = 1;
    std::size_t max_chunks = 0;

    AlignedBuffer<LeafId> leaf_ids;
    std::vector<HistBin> ctr_group_hists; // CTR jobs' histograms, built kGroup at a time
    // CTR histograms of the previous level, one per scored job, for histogram subtraction. Valid
    // only for (ctr_prev_tree, ctr_prev_depth); an empty hist means the job's was not kept.
    struct CtrLevelHist {
        CtrProjection proj;
        CtrKind kind = CtrKind::TargetMean;
        std::uint8_t prior_id = 0;
        std::size_t stride = 0;
        std::vector<HistBin> hist;
        std::size_t f32_off = 0;
        std::size_t f32_len = 0;
    };
    std::vector<CtrLevelHist> ctr_prev;
    std::vector<CtrLevelHist> ctr_cur;
    std::size_t ctr_prev_tree = static_cast<std::size_t>(-1);
    std::size_t ctr_prev_depth = static_cast<std::size_t>(-1);
    bool ctr_prev_f32_valid = false;
    AlignedBuffer<HistBin> oblique_thread_hists;
    // MITER_EXP_OBL_QBINS (research switch, off by default; notes/binning/AMENDMENT_1.md): the
    // oblique threshold search bins each candidate projection into kObliqueBins equal-count bins
    // over the level's rows instead of equal-width bins. qb_buf: per thread, the n projections, a
    // copy of the valid ones and scratch for the rank selection. Not combined with MITER_EXP_UGAIN.
    bool obl_qbins = false;
    std::vector<std::int64_t> qb_buf;
    // MITER_EXP_OBLW (research switch, off by default; exp/widediag): how oblique candidates are
    // drawn. Bit 1 ("w"): the k features by history weight s_f + 1, s_f = the fit's earlier level
    // wins of feature f (axis win 1, oblique member 1/k), i.e. the posterior mean of a Beta(1, 1)
    // prior over "f wins a level" with the same number of chances for every feature. Bit 2 ("g"):
    // the weights from one Newton step on the chosen features, w = A^-1 b with A the hessian-
    // weighted within-leaf covariance of their codes and b the within-leaf covariance with -g.
    int oblw = 0;
    std::vector<double> oblw_score;
    AlignedBuffer<HistBin> wave_hists;
    std::vector<std::size_t> prev_axis_offsets;
    AlignedBuffer<HistBin> prev_axis_hists;
    AlignedBuffer<std::uint32_t> small_rows;
    AlignedBuffer<LeafId> small_pairs;
    AlignedBuffer<float> small_g;
    AlignedBuffer<float> small_h;
    std::vector<std::size_t> chunk_small_counts;
    std::vector<std::size_t> chunk_small_offs;
    bool unit_h = false;
    std::vector<double> chunk_leaf_g;
    std::vector<double> chunk_leaf_h;
    std::vector<std::int32_t> chunk_leaf_c;
    // oblique_sample_rows: the strided sample and the exact refit of the winning direction.
    std::vector<std::uint32_t> samp_rows;
    std::vector<float> samp_g;
    std::vector<float> samp_h;
    std::vector<LeafId> samp_leaf;
    std::vector<std::uint64_t> samp_qw; // MITER_EXP_QHIST packed words of the sample
    std::vector<HistBin> samp_hist;
    std::vector<std::int64_t> samp_proj;
    std::vector<HistBin> multi_hists;      // single-threaded grouped oblique pass2
    std::vector<HistBin> axis_multi_hists; // grouped axis histograms, 4 per thread
    std::vector<std::int32_t> samp_proj32; // k <= 3 refit on contiguous rows
    std::vector<std::int64_t> samp_chunk_min;
    std::vector<std::int64_t> samp_chunk_max;
    std::vector<std::int16_t> samp_codes; // sampled rows' codes, column-major (no bagging only)
    std::size_t samp_codes_stride = 0;    // row stride samp_codes was built for; 0 = none
    // efb: bundles of mutually exclusive numeric features. A bundle column holds 0 where every
    // member is at its default (most frequent) bin, else 1 + member offset + the member's bin slot.
    struct EfbBundle {
        std::vector<std::uint32_t> members;
        std::uint16_t n_bins = 0;
        std::size_t prev_offset = 0;
    };
    std::vector<EfbBundle> efb_bundles;
    std::vector<std::int32_t> efb_bundle_of;    // per feature: bundle index or -1
    std::vector<std::uint16_t> efb_offset_of;   // per feature: first bundle bin of its slots
    std::vector<std::uint8_t> efb_default_code; // per feature: its default bin code
    AlignedBuffer<std::uint8_t> efb_cols;       // n_bundles x n rows
    AlignedBuffer<HistBin> efb_hists;           // n_bundles x max_level_leaves x 256

    // MITER_EXP_QHIST (research switch, off by default): quantized gradients per tree.
    struct QHistConfig {
        int bits = 0;      // 0 = off; else gradient levels |q_g| <= 2^(bits-1)-1, q_h <= 2^bits-1
        bool renew = true; // leaf values from the exact gradients
        bool int_kernels = true; // integer histogram kernels (else double kernels, same result)
    } qcfg;
    bool q_int = false;       // this tree: integer kernels active
    double q_gs = 1.0;        // this tree's gradient step (a power of two)
    double q_hs = 1.0;        // this tree's hessian step (a power of two)
    AlignedBuffer<float> q_g; // dequantized gradients q_g * q_gs (in the order of g_seq)
    AlignedBuffer<float> q_h;
    AlignedBuffer<std::uint64_t> q_w;      // packed per-row words (q_g level, q_h level, 1)
    AlignedBuffer<std::uint64_t> small_qw; // collect_small_pair_rows' rows, packed words
    unsigned q_hshift = 0U;                // bit offset of the hessian field (= count width)
    unsigned q_gshift = 0U;                // bit offset of the gradient field
    AlignedBuffer<QBin> q_axis;            // mirrors axis_multi_hists
    AlignedBuffer<QBin> q_prev;            // mirrors prev_axis_hists
    AlignedBuffer<QBin> q_obl;             // mirrors multi_hists
    AlignedBuffer<QBin> q_obl1;            // mirrors oblique_thread_hists

    // honest_min_depth: gradients with B rows zeroed (the split search's view) and each row's
    // half (1 = B), in the order of g_seq.
    std::vector<float> honest_g;
    std::vector<float> honest_h;
    std::vector<std::uint8_t> honest_b;

    // MITER_EXP_UGAIN (research switch, off by default): the debiased all-pairs gain. Each
    // child's Newton score G^2 / (H + lambda) becomes (G^2 - Q) / (H + lambda), where Q is the
    // sum of g^2 over its rows (the rows' self-fit). With mode 1 a level is kept only when its
    // best debiased gain is > min_gain_to_split (0 by default). Mode 2 also requires the lower
    // bound gain - z * SE > 0. Symmetric trees only. EFB and oblique_sample_rows are not used
    // while it is on; MITER_EXP_QHIST cannot be combined. Histogram subtraction stays on: Q is
    // additive like G and H, so the large child's Q histogram is parent - small (ug_qprev).
    struct UGainConfig {
        // 0 = off, 1 = debiased gain + stop at <= 0, 2 = also the LCB stop, 3 = "pq": as 1 with
        // the pooled-noise Q (core/exp_noise.hpp; also used by A2, PSEL / MAXT's nu, B2 and EBCAT).
        int mode = 0;
        double z = 1.0; // MITER_EXP_UGAIN_Z (mode 2)
        // MITER_EXP_UGAIN_NOSUB=1 (test hook, read only while UGAIN is on): no histogram
        // subtraction, every Q / G / H histogram summed from the rows. Same model up to the last
        // bit of the sums; the tests compare the two paths.
        bool nosub = false;
    } ucfg;
    std::vector<float> ug_g2; // g^2 per row, in the order of g_seq
    // ug_g2 holds (g s)^2 with s = 2^-k (2^k just above the tree's max |g|), so it neither
    // overflows nor underflows float32; every reader multiplies its double sums by ug_g2_us = 2^2k.
    // A power-of-two scale leaves the float rounding of g^2 unchanged: identical sums whenever g^2
    // fits float32. Was a refusal to fit max weight x max |y| > 2^60 (gem-f32-overflow, V4 triage).
    double ug_g2_us = 1.0;
    float ug_g2_s = 1.0F;
    std::vector<HistBin> ug_qhist;     // Q histograms (.g = sum of g^2), mirrors axis_multi_hists
    std::vector<HistBin> ug_qprev;     // previous level's Q histograms, mirrors prev_axis_hists
    std::vector<HistBin> ug_qobl;      // Q histograms, mirrors oblique_thread_hists
    std::vector<std::int64_t> ug_proj; // oblique projections, n rows per thread
    const double* ug_leaf_q = nullptr; // Q per leaf of the current level (during the search)
    // Storage of the current level's Q per leaf (ug_leaf_q points here, never at the stack: GCC
    // -Wdangling-pointer). SFLIP shadow growths finish before the real tree's levels use it.
    std::vector<double> ug_leaf_q_buf =
        std::vector<double>(256U, 0.0); // >= mc_k << max_depth (prepare)
    // MITER_EXP_UGAIN=pq: the current level's noise model (core/exp_noise.hpp), set per level
    // during the search: ug_phi[l] = leaf l's posterior noise per unit hessian, ug_d0 the level's
    // prior degrees of freedom. ug_pq_active is false outside a pq search.
    bool ug_pq_active = false;
    // The tree's search never reads a Q (sum of g^2): the level's noise model is BRD phi's
    // (d0 = inf: exp_noise::child_q returns H phi without its Q argument), no Welch floor
    // (regression only), no sparsebin sandwich, no A1 "q" scale, and every categorical column
    // that reaches the scan is one-hot (catanova's ANOVA takes the others; the partition scan
    // reads Q through EBCAT). Then g^2, the Q histograms and the levels' Q sums are not built
    // (grow_symmetric_tree sets it per tree; the scanners take a null Q histogram as all zeros).
    bool ug_skip_q = false;
    // Sizes of the Q buffers (prepare); allocated by the first tree that reads Q.
    std::size_t ug_qhist_n = 0U;
    std::size_t ug_qprev_n = 0U;
    std::size_t ug_qobl_n = 0U;
    std::size_t ug_g2_n = 0U;
    double ug_d0 = 0.0;
    std::vector<double> ug_phi = std::vector<double>(256U, 0.0); // >= mc_k << max_depth (prepare)
    // MITER_EXP_BRD=welch: the level's leaf means G / H (the one-row Welch floor's parent mean).
    std::vector<double> ug_mu = std::vector<double>(256U, 0.0); // >= mc_k << max_depth (prepare)
    // MITER_EXP_BRD=regfaith: set by the booster for squared-loss fits (ksmyth / welch / pbox act
    // on regression only); the level's pooled within-leaf excess kurtosis at the posterior phi
    // (pbox).
    bool brd_reg = false;
    // Regression: the target's (weighted) variance, the scale of the BRD floors on y-unit
    // variances (#57); 1 otherwise. Set by the booster.
    double brd_vref = 1.0;
    double brd_k4cat = 0.0;
    // MITER_EXP_BRD=catbin: the level's pooled within-leaf excess kurtosis, sign kept.
    double brd_k4bin = 0.0;
    // MITER_EXP_FAST=pairgate: adaptive backoff across trees when pair_run(false) misses repeatedly.
    std::size_t pair_miss_streak = 0U;
    std::size_t pair_skip_left = 0U;
    // MITER_EXP_FAST=oblpool / oblsmart: per-tree binned oblique projection pool + past-tree gain.
    struct OblPoolCand {
        std::uint8_t k = 0U;
        std::uint32_t features[3] = {};
        std::uint32_t num_indices[3] = {};
        std::int16_t weights[3] = {};
        std::int16_t fill[3] = {};
        bool nan_fill = false;
        bool fine = false;
        std::uint32_t n_cuts = 0U;
        std::int64_t pmin = 0;
        std::int64_t range = 1;
        std::int64_t qe[64] = {};
        bool has_nan = false;
    };
    std::vector<OblPoolCand> obl_pool_cands;
    std::vector<std::uint8_t> obl_pool_codes; // m * n (unique rows)
    std::vector<HistBin> obl_pool_hists;      // m * max_level_leaves * 65 (for subtraction)
    std::vector<HistBin> obl_pool_prev;       // m * max_prev_leaves * 65
    std::vector<double> obl_feat_gain;        // p_num cumulative past-tree feature gain (oblsmart)
    bool obl_pool_ready = false;
    bool obl_pool_use_sub = false;
    std::size_t obl_pool_tree = 0U;
    bool obl_pool_valid_across = false;
    // MITER_EXP_FAST=axisfast: fused regression Q (sum g^2) inside HistBin::h.
    bool regq_active = false;
    std::vector<double> regq_small_g; // unused placeholder (uses small_g directly)
    // MITER_EXP_FAST=f32hist: 12-byte compact HistBinF32 buffers (2x smaller than 24B HistBin).
    struct HistBinF32 {
        float g = 0.0F;
        float h = 0.0F;
        std::int32_t c = 0;
    };
    static_assert(sizeof(HistBinF32) == 12U, "HistBinF32 must be 12 bytes");
    std::vector<HistBinF32> axis_hists_f32;
    std::vector<HistBinF32> prev_hists_f32;
    std::vector<HistBinF32> obl_pool_hists_f32;
    std::vector<HistBinF32> obl_pool_prev_f32;
    // MITER_EXP_FAST=ctrfast2: compact max_stride f32 CTR buffers + flat prev/cur storage.
    std::vector<HistBinF32> ctr_group_hists_f32;
    std::vector<HistBinF32> ctr_prev_f32_buf;
    std::vector<HistBinF32> ctr_cur_f32_buf;
    bool f32hist_active = false;
    // MITER_EXP_SMALLH (research switch, off by default; needs MITER_EXP_UGAIN=pq): every
    // estimate that uses a unit's hessian sum H as its information uses the secant information
    // exp_noise::sec_h(G, H, sh_r) instead (leaf values, the debiased gains and their pooled Q,
    // the Smyth fit, A2, B2, nu, the EBCAT weights), and MAXT / A1-SF are calibrated once per
    // gradient stream (each class of per-class multiclass trees) instead of once per fit.
    // smallh = the switch is set (read by prepare); sh_r = the loss's R, set by the booster for
    // each fit: 1 for binary log loss, 1/2 for softmax (miter's hessian 2p(1-p)), 0 for squared
    // loss and for the shared multiclass sketch (unit hessians). sh_r = 0: no change at all.
    // smallh_eb ("eb" token): each tree's leaf values are the posterior means under one prior
    // N(0, tau^2) fitted over its leaves, -G / (H~ + lambda + phi_l / tau^2), in place of A2's
    // per-leaf factor (exp_noise::leaf_tau2).
    bool smallh = false;
    bool smallh_eb = false;
    // MITER_EXP_BRD (research switch, off by default; notes/miter_v2/PORT_W1.md): pieces of the
    // BRD v2.1 prototype (notes/gemini_brd_v21/REPORT.md) on this engine, one token each (see
    // brd_config_from_env). Read by prepare; the booster reads it too (units, phi, stop).
    struct BrdConfig {
        bool units = false;     // F2c/F2d: lambda in units of one row's sup hessian (booster)
        bool phi = false;       // F2b: one empirical-Bayes classification phi per level
        bool sparsebin = false; // F4a: sandwich floor of a binary categorical's child noise
        bool stop = false;      // F8: in-currency stop without a validation set (booster)
        bool stopv = false;     // stopv: the F8 stop also beside early stopping (earlier wins)
        bool mccal = false;     // F5: per-class MAXT calibration streams (without SMALLH)
        bool catsc = false;     // F5 / §6.2: EBCAT's DerSimonian-Laird Q from sc_2ll (SMALLH)
        bool obl = false;       // v2.1 whitened oblique directions, exact projections (exp_obl)
        // MITER_EXP_BRD=core (= wy,ebdq,bp; notes/miter_v2/PORT_CORE.md, core/exp_brd.hpp):
        bool wy = false;     // stage 5: joint WY bar, Storey m_bar, SBB evidence, lookahead keep
        bool ebdq = false;   // EBDQ depth for evidence-free trees (needs wy)
        bool bp = false;     // stage 6: Gaussian tree posterior + exact 1-D MAP leaves (needs wy)
        bool step = false;   // F8 incurr_step: posterior-coupled step in [lr, 2 lr] (needs wy)
        bool ebdqw = false;  // EBDQ_WCNT_S: K_hat from the strict weighted count (replaces ebdq's)
        bool oblkne = false; // AUDIT_W23 P-1: the oblique family's cut count = its distinct edges
        // Piece 6, oblique fidelity (needs obl; `oblfaith` = all three;
        // notes/miter_v2/PORT_CORE.md):
        bool oblraw = false;   // whitener moments / correlation from the raw floats (no Q16 clip)
        bool obldual0 = false; // no MITER_EXP_QB=dual quantile copies in the oblique pool
        bool oblnan0 = false;  // a NaN input at z = 0 in the projection (missing bin: all k NaN)
        // MITER_EXP_BRD=oblfine (needs obl; sets obldual0): projections on the inputs' 24-bit fine
        // codes (Dataset::fine_codes), int64 sums and thresholds (notes/obl_gap_49/REPORT.md).
        bool oblfine = false;
        // MITER_EXP_BRD=pair (needs wy; piece 4): the within-leaf 2-way interaction screen at
        // depth <= 2 when the level has no net evidence (exp_pair.hpp).
        bool pair = false;
        // MITER_EXP_BRD=pairall (needs pair; notes/v3clean): the screen sees every numeric column
        // (not the first 64 in column order); beyond its work budget, the columns with the best
        // leaf-pooled main effect (exp_pair::select_columns), and the bar counts the pairs
        // screened.
        bool pairall = false;
        // MITER_EXP_BRD=obledge (needs obl; brd-speed fix 2): a candidate's hybrid edges from a
        // systematic sample of at most exp_obl::kEdgeSample of the level's valid projections
        // (every ceil(nv / kEdgeSample)-th in row order); histogram and gain stay on all rows.
        bool obledge = false;
        // MITER_EXP_BRD=obltop (needs obl; brd-speed round 2): under UGAIN, rank the level's
        // oblique candidates by a cheap screen (sampled hybrid edges, plain gain) and run the exact
        // path on the best 3 only; the candidate count m of A1 is unchanged.
        bool obltop = false;
        // Piece 3, regression noise (needs MITER_EXP_UGAIN=pq; `regfaith` = all three):
        bool ksmyth = false; // kurtosis-adjusted log-scale Smyth EB of the leaves' phi
        bool welch = false;  // Bessel-corrected within-child Welch floor of a child's noise
        bool pbox = false;   // Pitman-Box kurtosis factor on categorical p-values
        // MITER_EXP_BRD=catfix (needs wy; notes/gemfix/README.md, Gemini 2026-12-10 A1): wy's
        // risk ranking scores a categorical on its signal, not on signal + noise: a one-hot
        // categorical (<= max_cat_to_onehot categories, binaries included) as an ordered family,
        // 0.5 q^2 (gain)^2 / (gain + nu), a grouped one by 0.5 q^2 gain (its gain is already the
        // shrunken signal). Off: 0.5 q^2 (gain + nu) for every categorical, so a dead binary
        // column with T ~ nu outranks a live numeric split.
        bool catfix = false;
        // MITER_EXP_BRD=catanova (needs wy; sets catfix; piece 4b, notes/miter_v2/PORT_CAT.md): a
        // column with >= 3 categories is scored by the prototype's two-level ANOVA-EB
        // (exp_cat::cat_anova, fix A2): its ln p enters Storey's list and the -ln p currency, its
        // partition is the best prefix of the EB (or SVD) order by the shrunk 2LL gain, and every
        // such column competes in wy's pick on 0.5 q^2 T_shr. Binary columns keep the scan.
        bool catanova = false;
        // MITER_EXP_BRD=paircat (needs pair; notes/miter_v2/PORT_CAT.md): the pair screen's
        // (num, cat) and (cat, cat) parts (exp_paircat.hpp); the bar counts all three kinds.
        bool paircat = false;
        // MITER_EXP_BRD=ctrbrd (needs wy; piece 4c, notes/miter_v2/PORT_CAT.md): CTR in wy's
        // -ln p currency (ADDENDUM_CTR / test_ctr_f7.py): the family winner's lp is Sidak-charged
        // for the J CTR jobs scanned, ranked with pen 2 ln J nu, adds one family to m_eff; CTR is
        // left out of the shadows; a TargetMean job whose best cut has a pooled slope of the
        // gradient on the CTR >= 0 (bounce-back) is no candidate. Cut scoring unchanged.
        bool ctrbrd = false;
        // MITER_EXP_BRD=ctrnoj (sets ctrbrd; notes/port_fix): ctrbrd without the J charge (the CTR
        // winner's lp is not Sidak-charged and its pick has no 2 ln J nu penalty); the sign gate,
        // the shadow exclusion and m_eff + 1 stay (PORT_CAT.md open question 1, option b).
        bool ctrnoj = false;
        // MITER_EXP_BRD=catdf (needs catanova; notes/port_fix): the ANOVA's main-effect test on
        // the EB-weighted statistic sum_b B_b q_b with Satterthwaite's effective degrees of
        // freedom (sum B)^2 / sum B^2: rare levels that the EB shrinks away stop counting as full
        // degrees of freedom (exp_cat::AnovaIn::eff_df).
        bool catdf = false;
        // MITER_EXP_BRD=catpool (needs catanova; notes/catpool): the ANOVA's leaf x category test
        // spends the main effect's degrees of freedom as the EB shrinks the levels (level b
        // spends (2 B_b - B_b^2)(1 - W_b / sum W), not 1): the joint test is the shrunk main
        // effect's share of Q_a plus the shrunk fit's residual on sum_l (cells_l - 1) degrees of
        // freedom, and tau_g^2 uses the residual's df (exp_cat::AnovaIn::pool_df).
        bool catpool = false;
        // MITER_EXP_BRD=catbin (needs catpool; notes/catbin): for a Bernoulli / softmax loss
        // (R > 0) the ANOVA's test in the score form G^2 / H (exact null mean, unlike the sc_2ll
        // form in 1-3-row cells), referred to the scaled chi-square with the level's pooled
        // kurtosis (sign kept) and cell sizes in rows (exp_cat::AnovaIn::score; brd_k4bin).
        // Squared loss: catpool unchanged.
        bool catbin = false;
        // MITER_EXP_BRD=catcomb (needs catanova; notes/catcomb): the ANOVA's main and joint tests
        // combined by the exact null of their minimum p-value (the joint statistic contains the
        // main one) instead of Bonferroni's min + ln 2 (exp_cat::AnovaIn::comb).
        bool catcomb = false;
        // MITER_EXP_BRD=sbtau (needs wy; notes/port_fix, Gemini fix A3): a level's tau^2 of its
        // main effect and interactions from the smooth Strawderman-Berger shrinkage
        // (exp_sb::sb_tau2) instead of q_d (c - df)_+ nu / W.
        bool sbtau = false;
        // MITER_EXP_BRD=shexbp (needs bp; acts under MITER_EXP_MC=shex only): the shared exact
        // multiclass tree gets BRD posterior leaves per class, each class with its own tau^2 from
        // its own (class, leaf) cells (Gemini's per-channel A3) and its own softmax MAP leaves,
        // instead of the booster's K Newton leaf vectors.
        bool shexbp = false;
        // MITER_EXP_BRD=deff (needs wy; notes/port_fix, Gemini Entry 3 / A2): a target-free
        // tight-X-cluster partition (exp_deff.hpp) and, at levels d >= 1, the design effect
        // D_eff = 1 + (m - 1) rho_excess of the level's leaf residuals multiplies the level's phi.
        bool deff = false;
        // R6 port (notes/port_v4, notes/astra_fix_r6/SPEC_CPP.md "Scalar depth and boosting"):
        // MITER_EXP_BRD=raw (needs wy; binary / regression): one depth per fit from the RELAY RAW
        // level test on the constant-prediction gradients (raw_select_depth), every tree grows
        // that many levels (no lookahead stop, no prefix keep; a level without a legal candidate
        // still ends the tree).
        bool raw = false;
        // MITER_EXP_BRD=hub (needs bp; regression): REG.hub, one Huber step on the posterior
        // leaf, tau = sqrt(2 phi log1p(count)).
        bool hub = false;
        // MITER_EXP_BRD=f8 (needs catanova): the R6 F8 pooled form of the ANOVA's Q_a also for
        // squared loss (R = 0), sum_b (sum_l (g~ - h mu))^2 / H_b * (sum_l h w_l / H_b).
        bool f8 = false;
        // Wide-data fixes (notes/wide_fix_v4, Gemini wide REPORT_2), each its own token:
        // MITER_EXP_BRD=wbar (needs wy): a level's chance bar is the WY-calibrated u0 = c_null
        // H(m_eff) itself, and its SBB q uses m_eff: no Storey m_bar, whose ksig term counts the
        // O(sqrt(m_eff)) sampling noise of the p-value list as signal and lowers the bar on pure
        // noise (-0.6 nats at p = 10, -3.4 at p = 22215; notes/wide_fix_v4/item1).
        bool wbar = false;
        // MITER_EXP_BRD=wpair (needs pair): the pair screen's seeded split takes whichever column
        // of the winning pair has the larger split gain at its median (ties: the lower column),
        // not always the lower column index (column-order dependence).
        bool wpair = false;
        // MITER_EXP_BRD=pairmt (needs pair; speed, same statistics): the pair screen and pairall's
        // column selection run on n_jobs threads (pairs / columns split by thread, every sum in
        // its sequential row order: the same bits).
        bool pairmt = false;
        // MITER_EXP_BRD=nolam (needs units; owner 2026-12-16, notes/bug_triage_v4/REPORT_2.md): no
        // lambda_l2 in the V4 statistics. Every place that reads the fit's lambda (the cut ranking
        // G^2 / (H + lam), the level noise's rho = mean (H/2) / (H/2 + lam), the oblique scan, the
        // MC_R6 channels) gets the unit prior the leaves use, lam_u = sup h x mean w (1 squared
        // loss, 1/4 binary, 1/2 softmax), i.e. lambda_l2 = 1 whatever the user set.
        bool nolam = false;
        // MITER_EXP_BRD=rawmono (needs raw; V4 audit #5, tracker #50): RAW's depth is monotone in
        // the evidence, k = max(min(2, cap), chain) when fewer than two levels pass (SPEC: one passed
        // level gives chain = 1 < the no-pass reserve min(2, cap)).
        bool rawmono = false;
        // MITER_EXP_BRD=rawnores (needs raw; owner 2026-12-16, E2): no reserve depth. When no level
        // passes, k = chain = 1: the depth comes from the evidence alone, and the absence of evidence
        // is left to the leaf shrinkage (q tau^2), so a no-evidence fit is shallow and heavily shrunk.
        bool rawnores = false;
        // MITER_EXP_BRD=rawmono2 (needs raw; owner 2026-12-16, E3 = E1 + E2): one k per fit, monotone
        // in the passed levels, no hand-set reserve without evidence: no level passes -> k = 1 (E2);
        // exactly one -> k = max(min(2, cap), chain) (E1); two or more -> RAW's max(chain, H0).
        bool rawmono2 = false;
        // MITER_EXP_BRD=regcap8 (needs raw; Gemini's outside redesign, notes/gemini_v4 DESIGN.md
        // module 4): regression fits clamp RAW's information cap floor(log2(n / (2 ln(p (n - 1)))))
        // to [1, 8] instead of [1, 6], so only large regression sets can reach depth 7-8; the fit's
        // max_depth gets that room when the formula exceeds 6 (smaller sets are untouched).
        bool regcap8 = false;
        // MITER_EXP_BRD=nominh (needs wy; V4 audit #6): no min_sum_hessian_in_leaf in the wy and
        // MC_R6 trees. One child side under the floor vetoed the candidate for the whole symmetric
        // level (every K = 3 MC_R6 tree, binary on separable data); the R6 spec has no such floor.
        bool nominh = false;
        // v41_critique ipi_bin: unweighted binary unit prior uses p_bar (1 - p_bar) instead of 0.25.
        bool ipi_bin = false;
        [[nodiscard]] bool any() const {
            return units || phi || sparsebin || stop || mccal || catsc || obl || wy || ebdq || bp ||
                   step || ebdqw || oblkne || oblraw || obldual0 || oblnan0 || oblfine || pair ||
                   obledge || obltop || ksmyth || welch || pbox || catfix || catanova || paircat ||
                   ctrbrd || ctrnoj || catdf || catpool || catbin || catcomb || sbtau || shexbp ||
                   deff || raw || hub || f8 || wbar || wpair || pairmt || nolam || rawmono ||
                   rawnores || rawmono2 || nominh || ipi_bin;
        }
    } brd;
    // MITER_EXP_BRD=raw: the fit's RELAY RAW depth (0: not chosen) and a depth probe's state
    // (raw_probe: a shadow-like growth that forces levels < raw_level and records the level
    // raw_level's family maxima; raw_state holds the forced splits and the winners).
    bool raw_task = false; // set by the scalar booster (binary / regression)
    std::size_t raw_depth = 0U;
    // RAW's depth cap clamp (prepare): 6, or under MITER_EXP_BRD=regcap8 for a regression fit
    // (raw_reg_hint, set by the booster before prepare) min(8, the formula's cap) when above 6.
    std::size_t raw_cap_max = 6U;
    bool raw_reg_hint = false;
    // MITER_EXP_MCR6 (core/exp_mcr6.hpp): this tree is an MC_R6 tree on C stacked projected
    // channels (mc_k = C): full depth raw_depth (no keep rule), no grower leaves; the kept levels'
    // posterior q_d and binary-categorical flags are handed back for the class-coordinate leaves.
    bool mcr6_tree = false;
    std::vector<double> mcr6_q;
    std::vector<char> mcr6_bincat;
    std::vector<double> v41_dev_ema; // v41 mckpe: per-level net evidence, running mean over trees
    std::size_t v41_dev_n = 0U;
    std::string raw_log; // the selection's levels, one line (TrainResult::raw_info)
    bool raw_probe = false;
    std::size_t raw_level = 0U;
    std::shared_ptr<void> raw_state;
    // fit(groups=) / fit(time=) (keyed lever 2, core/exp_keyed.hpp): how many RELAY RAW levels and
    // null draws, and WY calibrations and shadow draws, used the projected null; the last time
    // block length; the fit's keyed line (TrainResult::keyed_info). Reset by the booster per fit.
    std::size_t keyed_raw_levels = 0U;
    std::size_t keyed_raw_draws = 0U;
    std::size_t keyed_wy_cals = 0U;
    std::size_t keyed_wy_draws = 0U;
    std::size_t keyed_block = 0U;
    // MITER_EXP_BRD=wy: each gradient stream's (maxt_stream) joint Westfall-Young bar per depth
    // (depths >= 3 use depth 2's), recalibrated at the stream's rounds 0, 16, 64, 256, 1024, ...
    struct BrdCoreStream {
        bool calibrated = false;
        std::size_t last_round = static_cast<std::size_t>(-1);
        std::array<exp_brd::WyCal, 8> cal{};
    };
    std::vector<BrdCoreStream> brd_streams;
    // MITER_EXP_BRD=ebdq: the fit's evidence-backed trees' votes sum_{d < k*} q_d (one list for
    // the fit, as the prototype's shared calibration state).
    std::vector<double> brd_votes;
    // MITER_EXP_BRD=ebdqw: per depth k = 2..8 the sum over evidence-backed trees of q_k 1(keep >=
    // k), and their number (fit-wide, as ebdq's votes).
    std::array<double, 7> brd_wsum{};
    std::size_t brd_wn = 0U;
    // A wy shadow (maxt_in_cal with wy): the largest U = -ln p_adj per depth 0..2 over the
    // axis / categorical / CTR families (ac) and over the oblique winner (ob), and the counts
    // of candidate features (m_ac) and oblique directions (m_ob) at the root.
    std::array<double, 3> brd_sh_ac{};
    std::array<double, 3> brd_sh_ob{};
    double brd_sh_mac = 0.0;
    double brd_sh_mob = 0.0;
    // The current level's candidate log p-values (wy), and whether each is the oblique winner.
    std::vector<double> brd_lps;
    std::vector<char> brd_lp_obl;
    // MITER_EXP_BRD=ctrbrd: the level's CTR jobs scanned (J) and the winner's border count.
    // MITER_EXP_BRD=shexbp: the last shex tree's posterior leaf values per (class, leaf) cell
    // (class k's leaf l at k 2^depth + l; empty when shexbp did not act).
    std::vector<double> bp_cell_vals;
    std::size_t ctr_brd_j = 0U;
    std::size_t ctr_brd_k = 0U;
    exp_pair::Columns pair_cols;   // MITER_EXP_BRD=pair: the screen's columns (per fit)
    exp_deff::Partition deff_part; // MITER_EXP_BRD=deff: the tight-X-cluster partition (per fit)
    std::vector<float> brd_gperm;  // a shadow's permuted gradients
    std::vector<float> brd_hperm;
    // Set by the booster for MITER_EXP_BRD=bp: the objective of the tree's leaves (0 = Gaussian
    // posterior mean, also the shared multiclass sketch; 1 = Bernoulli MAP; 2 = softmax MAP of
    // class brd_k of brd_K), the labels, the sample weights (nullptr: unit), the scores before the
    // tree (multiclass: the round's start, class-major K x n; binary: nullptr, the grower's
    // train_scores) and one row's information l_unit (sup h x mean weight).
    int brd_obj = 0;
    const double* brd_y = nullptr;
    const double* brd_w = nullptr;
    const double* brd_F = nullptr;
    std::size_t brd_K = 1U;
    std::size_t brd_k = 0U;
    double brd_lunit = 1.0;
    // MITER_EXP_BRD=obl: the fit's unit-SD statistics and correlations of the eligible codes
    // (built at the first oblique search of the fit).
    exp_obl::Whitener obl_wh;
    // BRD phi: Var(g_i) / h_i at nominal dispersion (exp_noise::eb_var_phi), set by the booster:
    // 1 binary, 1/2 softmax; 0 = keep the Smyth fit (regression, sample weights, shared sketch).
    double brd_u_ratio = 0.0;
    // MITER_EXP_FABLE bbq: mean evidence q_d over the grown levels of the last fitted tree (-1: none)
    double fable_q = -1.0;
    // MITER_EXP_FABLE sn: this tree's score-noise dose (0: off), set by the booster
    double fable_sn = 0.0;
    // BRD stop: the last tree's root-level evidence above MAXT's bar, (gain - kappa tau_0 nu) /
    // (2 nu) (about nats); -inf when the root had no valid candidate. Under wy: the tree's largest
    // net evidence U - null_bar over the candidate winners of every level grown (test_stop_f8.py's
    // hook on sbb_post_prob_v2), and brd_q its SBB posterior (stop, step).
    double brd_dev = 0.0;
    double brd_q = 0.0;
    double sh_r = 0.0;
    // sh_hcap: sup h per row, 1 / (4 R), for the smoothness cap of exp_noise::sec_h (rows *
    // sh_hcap); set by the booster with sh_r; 0 with sample weights (rows * sup h unknown) or the
    // nocap token.
    double sh_hcap = 0.0;
    bool smallh_nocap = false;
    // SMALLH: the stream of the next tree (the class of a per-class multiclass tree, else 0); the
    // calibration of each stream is kept in maxt_streams while another stream's is in use.
    std::size_t maxt_stream = 0U;
    std::size_t maxt_loaded = 0U;
    // MITER_EXP_BRD=mccal and MITER_EXP_SMALLH (per-class streams): the class stream's own round
    // (the booster's t), on which MAXT's recal doubling schedule runs instead of the global tree
    // index t K + k (at K = 3 class 0's trees 3t never hit a power of 2). SIZE_MAX = schedule on
    // the tree index (every other fit).
    std::size_t maxt_round = static_cast<std::size_t>(-1);
    struct MaxtStreamCal {
        bool calibrated = false;
        std::array<double, 8> tau{};
        std::array<double, 8> raw{};
        std::array<double, 8> nu{};
        std::array<int, 8> cnt{};
        std::array<std::array<exp_a1::SfCal, 8>, 4> a1sf{};
        std::size_t last_cal = 0U; // MAXT recal=1: tree index of this stream's last calibration
    };
    std::vector<MaxtStreamCal> maxt_streams;
    // MITER_EXP_MAXT / MITER_EXP_PSEL (research switches, off by default; exp/maxt,
    // notes/maxt/PREREG.md). MAXT keeps a level at depth d >= floor only if its best gain is
    // > kappa * tau_d * nu_d, where nu_d = s^2 * rho is the level's null scale (pooled within-leaf
    // gradient variance per unit hessian, times the mean lambda shrink of a child) and tau_d is
    // calibrated once per fit by SFLIP: `reps` shadow growths of the fit's first tree on
    // sign-flipped gradients (a separate hash stream, so the fit's own random draws are
    // untouched), tau_d = mean over the shadows of (best gain at depth d) / nu_d. PSEL ranks the
    // split families (an axis feature, a categorical feature, the oblique winner, the CTR winner)
    // by gain - nu_d * pen(family), pen = 2 ln m_eff from a frozen table (notes/maxt).
    struct MaxtConfig {
        bool on = false;         // MITER_EXP_MAXT set
        double kappa = 1.0;      // keep iff best gain > kappa * tau_d * nu_d
        int floor = 3;           // levels d < floor are never stopped by MAXT
        int reps = 16;           // SFLIP shadow growths
        bool replace_h3 = false; // h3=replace: honest_min_depth is ignored while MAXT is on
        bool psel = false;       // MITER_EXP_PSEL set
        bool recal = false;      // recal=1: SFLIP re-run at trees 1, 2, 4, 8, ... (exp/widediag)
    } maxt;
    std::size_t maxt_last_cal = 0; // tree index of the last SFLIP calibration
    bool maxt_in_cal = false;      // a SFLIP shadow growth is running
    bool maxt_calibrated = false;  // tau_d known for this fit
    std::array<double, 8> maxt_tau{};
    std::array<double, 8> maxt_raw{}; // mean best gain of the shadows (diagnostic)
    std::array<double, 8> maxt_nu{};  // mean nu_d of the shadows (diagnostic)
    std::array<int, 8> maxt_cnt{};    // shadows that reached depth d with a valid split
    std::vector<float> maxt_gflip;

    // MITER_EXP_A1 / MITER_EXP_B2 (research switches, off by default; exp/ugain2-b,
    // notes/ugain2/IMPL_B.md). A1 ranks the split families like PSEL, with the penalty
    // nu * 2 ln T, T = a closed-form look-elsewhere trial factor (core/exp_lookelsewhere.hpp);
    // mode 2 ("q") takes nu from MITER_EXP_UGAIN's Q channel. B2 grows every symmetric tree to
    // max_depth (no stop at gain <= min_gain_to_split) and then removes whole levels from the
    // bottom while the summed debiased gain sum (G^2 - Q) / (H + lambda), children minus parents,
    // of the removed levels is <= 0 (mode 2, "pen": minus each level's family penalty).
    struct U2Config {
        // 0 = off, 1 = nu from the level (PSEL's), 2 = nu from the Q channel, 3 = "sf" (nu from
        // the level, p-values recalibrated per family class on SFLIP shadows: A1-SF)
        int a1 = 0;
        int b2 = 0;         // 0 = off, 1 = debiased gain, 2 = minus the penalty, 3 = MAXT bar (sf)
        std::string b2_log; // MITER_EXP_B2_LOG: one line per tree (diagnostic)
    } u2;
    // A1: per feature, the bin codes present in the fit's data (numeric: not counting NaN), i.e.
    // cutpoints + 1 of an axis scan, or the categories of a categorical.
    std::vector<double> a1_codes;
    // A1-SF (MITER_EXP_A1=sf): family classes 0 = one-cut axis feature, 1 = axis scan (k >= 2),
    // 2 = one-hot categorical, 3 = grouped categorical (the oblique and CTR winners use class 1's
    // calibration and are not recorded). The
    // SFLIP shadows (run as for MITER_EXP_MAXT, with its reps) record each candidate family's
    // ln V = ln(-ln(1 - p_adj)) per class and depth (a1sf_logv; p_adj = 1 counted in a1sf_cens);
    // after them each (class, depth) gets its fit (exp_a1::fit_sf), used by every later tree of
    // the fit. A (class, depth) without enough shadow statistics uses the nearest depth's fit of
    // its class (the shallower on a tie), or A1 unchanged if the class has none.
    static constexpr std::size_t kA1SfClasses = 4U;
    static constexpr std::size_t kA1SfDepths = 8U;
    std::array<std::array<std::vector<double>, kA1SfDepths>, kA1SfClasses> a1sf_logv;
    std::array<std::array<double, kA1SfDepths>, kA1SfClasses> a1sf_cens{};
    std::array<std::array<exp_a1::SfCal, kA1SfDepths>, kA1SfClasses> a1sf_cal{};

    // MITER_EXP_LOO_F (research switch, off by default): the training scores move by each row's
    // leave-one-out leaf value; the stored leaves (prediction, validation) are unchanged.
    bool loo_f = false;

    // MITER_EXP_A2 (research switch, off by default): each leaf value is shrunk by the factor
    // a2_leaf_factor(a2, G, Q), Q = sum of g^2 over the leaf's rows (the same g whose sum is G).
    // 0 = off, 1 = hard (1 - Q / G^2)_+, 2 = soft G^2 / (G^2 + Q). The tree structure is
    // unchanged. Symmetric trees only.
    int a2 = 0;

    // MITER_EXP_EBCAT (research switch, off by default; notes/idcat/EBCAT_PREREG_DRAFT.md): the
    // grouped (partition) categorical search runs on empirical-Bayes shrunken per-category
    // gradient sums (ebcat_tau2 / ebcat_shrunk_g in core/categorical.hpp), with the noise
    // variance v = sum g^2 / sum h of each tree (with MITER_EXP_UGAIN=pq: each leaf's posterior
    // phi). Acts on leaf-wise trees too. Not combined with MITER_EXP_QHIST. With MITER_EXP_UGAIN a
    // shrunken partition is scored by its posterior expected gain (notes/full/NOISE_AUDIT.md).
    // Tokens (symmetric trees only): "ctr" = the CTR candidates' bins get the same shrinkage;
    // "pen" = PSEL / A1 charge a shrunken partition the look-elsewhere penalty of its cut position
    // only (an ordered family of min(C - 1, 2 max_cat_threshold) cuts), not the grouped one;
    // "smooth" = the estimated prior replaces cat_smooth (ordering) and cat_l2 (gain) of a shrunken
    // partition. "full" = 1,ctr,pen,smooth. "ctr=trend" (implies ctr; tracker ebcat-ctr-token,
    // notes/ugain2/ebtrend/): the CTR bins are shrunk toward a per-leaf weighted line in the bin's
    // CTR value instead of the leaf mean (an empirical-Bayes meta-regression; ebcat_tau2_trend),
    // the job is kept at tau2 = 0, and each threshold is charged the slope's sampling variance
    // (unbiased estimate of the trend's gain).
    struct EbcatConfig {
        bool on = false;
        bool ctr = false;
        bool ctr_trend = false;
        bool pen = false;
        bool smooth = false;
    } ebcat;
    double ebcat_v_cur = -1.0; // this tree's v while EBCAT is on (-1 = off)
    // MITER_EXP_STEP (research switch, off by default; set by the booster): when step_stats is
    // true, every tree leaves its signal and total scores over the final leaves,
    // step_sig = sum_l (G_l^2 - Q_l) / (H_l + lambda) and step_tot = sum_l G_l^2 / (H_l + lambda)
    // (Q_l = sum of g^2 over the leaf's rows; 0 for an empty tree), for the model-level step.
    bool step_stats = false;
    double step_sig = 0.0;
    double step_tot = 0.0;

    void prepare(const Dataset& ds, const Params& params);
};

// MITER_EXP_EBCAT: unset / "0" = off; "1" = on; or a comma list of 1, ctr, ctr=trend, pen, smooth;
// "full" = 1,ctr,pen,smooth.
// Throws std::invalid_argument on another value.
SymmetricWorkspace::EbcatConfig ebcat_config_from_env();
// MITER_EXP_EBCAT on (any accepted value but off).
bool ebcat_from_env();

// MITER_EXP_OBL_QBINS: unset / "0" = off, "1" = on; throws std::invalid_argument on another value.
bool obl_qbins_from_env();
int oblw_from_env();

// MITER_EXP_SMALLH: unset / "0" = off (0); else a comma list of "1" (on: bit 1), "eb" (on with the
// pooled leaf prior, exp_noise::leaf_tau2: bit 2), "nocap" (on without the smoothness cap of
// exp_noise::sec_h: bit 4). Throws std::invalid_argument on another value, and when it is on
// without MITER_EXP_UGAIN=pq (its gains are the pooled-noise debiased gains).
int smallh_from_env();

// MITER_EXP_BRD: unset / "0" = off; else a comma list of the tokens units, phi, sparsebin, stop,
// mccal, catsc, or "all" (every token). Throws std::invalid_argument on another token and when a
// token's base is missing: phi, sparsebin and catsc need MITER_EXP_UGAIN=pq, catsc also
// MITER_EXP_SMALLH, stop and mccal MITER_EXP_MAXT.
SymmetricWorkspace::BrdConfig brd_config_from_env();

// MITER_EXP_SMALLH's R for an objective (exp_noise::sec_h): 1 binary, 1/2 multiclass (miter's
// softmax hessian 2p(1-p)), 0 regression.
double smallh_loss_r(Objective objective) noexcept;

// Reads and validates MITER_EXP_OBL_QBINS, MITER_EXP_EBCAT, MITER_EXP_UGAIN (with _Z, _NOSUB),
// MITER_EXP_LOO_F, MITER_EXP_A2, MITER_EXP_MAXT / _PSEL and MITER_EXP_A1 / _B2; throws
// std::invalid_argument on a bad value. Called for every grow policy: leaf-wise trees ignore valid
// values (the Python estimator warns once per fit) but reject invalid ones like symmetric trees;
// MITER_EXP_EBCAT is the exception, it acts on leaf-wise trees too.
void validate_exp_switches_from_env();

// MITER_EXP_A2: the leaf value's shrink factor in [0, 1] for a leaf with gradient sum G and
// Q = sum of g_i^2 over its rows (Wiener / James-Stein: 1 - Q / G^2 estimates the leaf's share of
// signal, with G^2 - Q the unbiased all-pairs estimate that MITER_EXP_UGAIN scores). mode 1 =
// (1 - Q / G^2)_+, mode 2 = G^2 / (G^2 + Q). Guards: G = 0 gives 1 (the value is 0 anyway); Q =
// +inf gives 0 in both forms; any other non-finite ratio (G^2 overflow) gives 1 (no change). No
// row floor: by Cauchy-Schwarz Q >= G^2 / n, so a one-row
// leaf gets 0 (hard) or 1/2 (soft), a two-row leaf at most 1/2 (hard): the factor itself shrinks
// small leaves hardest.
inline double a2_leaf_factor(int mode, double G, double Q) noexcept {
    const double g2 = G * G;
    if (!(g2 > 0.0)) {
        return 1.0;
    }
    const double q = (Q > 0.0) ? Q : 0.0;
    if (!std::isfinite(q)) {
        return 0.0;
    }
    const double f = (mode == 1) ? 1.0 - q / g2 : g2 / (g2 + q);
    if (!std::isfinite(f) || f > 1.0) {
        return 1.0;
    }
    return (f > 0.0) ? f : 0.0;
}

// MITER_EXP_B2: the depth K in [0, grown] that maximises the summed debiased gain of the kept
// levels, sum_{j < K} gain[j]; ties go to the shallower depth.
inline std::size_t b2_keep_depth(const double* gain, std::size_t grown) noexcept {
    std::size_t keep = 0U;
    double best = 0.0;
    double prefix = 0.0;
    for (std::size_t k = 1U; k <= grown; ++k) {
        prefix += gain[k - 1U];
        if (prefix > best) {
            best = prefix;
            keep = k;
        }
    }
    return keep;
}

Tree grow_symmetric_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                         std::size_t tree_index, TreeWorkspace& ws, std::size_t n_root,
                         bool bagging, double* train_scores,
                         const CtrGrowContext* ctr_ctx = nullptr);

} // namespace miter
