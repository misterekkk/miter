#include <lignum/lignum.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"
#include "model/oblivious.hpp"
#include "util/fast_div.hpp"

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

TEST(SymmetricTreeTest, StructureAndExactHandComputedTinyRegression) {
    // n = 8, p = 2, depth = 2 (4 leaves), no regularization (lam = 0), m_mult = 0 (axis-only).
    // f0 encodes left/right sign (-2 vs +2), f1 encodes inner (-1 vs +1).
    const std::vector<double> X = {
        -2.0, -1.0, // row 0 -> quadrant (L, L): y = 0
        -2.0, -1.0, // row 1 -> (L, L): y = 0
        -2.0, 1.0,  // row 2 -> (L, R): y = 4
        -2.0, 1.0,  // row 3 -> (L, R): y = 4
        2.0,  -1.0, // row 4 -> (R, L): y = 8
        2.0,  -1.0, // row 5 -> (R, L): y = 8
        2.0,  1.0,  // row 6 -> (R, R): y = 12
        2.0,  1.0,  // row 7 -> (R, R): y = 12
    };
    const std::vector<double> y = {0.0, 0.0, 4.0, 4.0, 8.0, 8.0, 12.0, 12.0};
    const auto ds = miter::Dataset::fit_numeric(X.data(), 8U, 2U, false);

    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 2;
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = 0.0;
    prm.m_mult = 0;
    prm.learning_rate = 1.0;
    prm.n_estimators = 1;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;

    const auto res =
        miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    ASSERT_EQ(res.model.trees.size(), 1U);
    // Stored in the oblivious form (one split per level) unless MITER_EXP_COMPACT_TREES=0;
    // checked here in the full form.
    const miter::Tree& stored = res.model.trees[0];
    ASSERT_EQ(stored.n_leaves, 4U);
    ASSERT_EQ(stored.oblivious, miter::compact_trees_enabled());
    const miter::Tree tree = miter::expand_oblivious(stored);
    ASSERT_EQ(tree.n_leaves, 4U);
    ASSERT_EQ(tree.nodes.size(), 7U);

    // Every level must share identical split params and complete binary child layout.
    EXPECT_EQ(tree.nodes[1].feature, tree.nodes[2].feature);
    EXPECT_EQ(tree.nodes[1].threshold_u16, tree.nodes[2].threshold_u16);
    for (std::size_t u = 0; u < 3U; ++u) {
        EXPECT_EQ(tree.nodes[u].kind, miter::NodeKind::Axis);
        EXPECT_EQ(tree.nodes[u].left_child, 2U * u + 1U);
        EXPECT_EQ(tree.nodes[u].right_child, 2U * u + 2U);
    }

    // With learning_rate = 1.0 and lam = 0, a single depth-2 tree fits exact quadrant means.
    std::vector<double> preds(8);
    miter::Evaluator::predict_raw(res.model, X.data(), 8U, 2U, false, preds.data());
    for (std::size_t i = 0; i < 8U; ++i) {
        EXPECT_NEAR(preds[i], y[i], 1e-12);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(preds[i]),
                  std::bit_cast<std::uint64_t>(res.final_train_scores[i]));
    }
}

TEST(SymmetricTreeTest, EdgeCasesConstantNanTinyAndEmptyLeaves) {
    const std::vector<double> X = {
        1.0, kNan, 0.0, // row 0: const col 0, all-NaN col 1
        1.0, kNan, 1.0, // row 1
        1.0, kNan, 2.0, // row 2
    };
    const std::vector<double> y = {1.0, 2.0, 5.0};
    const auto ds = miter::Dataset::fit_numeric(X.data(), 3U, 3U, false);

    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 3; // 8 leaves for only 3 rows -> leaves with count 0 must cleanly get 0.0
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = 1.0;
    prm.n_estimators = 2;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;

    const auto res =
        miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    std::vector<double> preds(3);
    miter::Evaluator::predict_raw(res.model, X.data(), 3U, 3U, false, preds.data());
    for (std::size_t i = 0; i < 3U; ++i) {
        EXPECT_TRUE(std::isfinite(preds[i]));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(preds[i]),
                  std::bit_cast<std::uint64_t>(res.final_train_scores[i]));
    }

    // Invalid max_depth > 8 must throw cleanly.
    prm.max_depth = 9;
    EXPECT_THROW(miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm),
                 std::invalid_argument);
}

TEST(SymmetricTreeTest, BitwiseEqualityTrainEvaluatorLignumAndJson) {
    constexpr std::size_t n = 1200U;
    constexpr std::size_t p = 8U;
    std::mt19937_64 rng(777);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> X(n * p);
    std::vector<double> y_reg(n);
    std::vector<double> y_bin(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            X[i * p + j] = (i % 19U == 0U && j == 1U) ? kNan : norm(rng);
        }
        const double f0 = X[i * p + 0U];
        const double f1 = std::isnan(X[i * p + 1U]) ? 0.5 : X[i * p + 1U];
        const double f2 = X[i * p + 2U];
        const double sig = 1.5 * f0 - f1 + 0.7 * f0 * f2;
        y_reg[i] = sig;
        y_bin[i] = (sig > 0.0) ? 1.0 : 0.0;
    }

    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);

    for (const auto obj : {miter::Objective::Regression, miter::Objective::Binary}) {
        const auto& y = (obj == miter::Objective::Regression) ? y_reg : y_bin;
        for (const int extra_opts : {0, 1}) {
            miter::Params prm{};
            prm.grow_policy = miter::GrowPolicy::Symmetric;
            prm.max_depth = 6;
            prm.min_data_in_leaf = 1;
            prm.lambda_l2 = 3.0;
            prm.m_mult = 2;
            prm.n_estimators = 5;
            prm.early_stopping_rounds = 0;
            prm.n_jobs = 4;
            prm.random_state = 19;
            if (extra_opts == 1) {
                prm.feature_fraction = 0.75;
                prm.bagging_fraction = 0.8;
                prm.extra_trees = true;
            }

            const auto res = miter::fit_booster(ds, obj, y, {}, nullptr, {}, {}, prm);
            std::vector<double> eval_preds(n);
            miter::Evaluator::predict_raw(res.model, X.data(), n, p, false, eval_preds.data());

            const std::string json = miter::model_to_json(res.model);
            const miter::Model reloaded = miter::model_from_json(json);
            std::vector<double> json_preds(n);
            miter::Evaluator::predict_raw(reloaded, X.data(), n, p, false, json_preds.data());

            const lignum::Model lm_knode = miter::to_lignum(res.model, 0, false);
            const lignum::Model lm_binned = miter::to_lignum(res.model, 0, true);
            std::vector<double> lig_knode(n);
            std::vector<double> lig_binned(n);
            lm_knode.predict_raw(X.data(), n, p, lig_knode.data(), 2);
            lm_binned.predict_raw(X.data(), n, p, lig_binned.data(), 2);

            for (std::size_t i = 0; i < n; ++i) {
                const auto ref_bits = std::bit_cast<std::uint64_t>(res.final_train_scores[i]);
                ASSERT_EQ(std::bit_cast<std::uint64_t>(eval_preds[i]), ref_bits);
                ASSERT_EQ(std::bit_cast<std::uint64_t>(json_preds[i]), ref_bits);
                ASSERT_EQ(std::bit_cast<std::uint64_t>(lig_knode[i]), ref_bits);
                ASSERT_EQ(std::bit_cast<std::uint64_t>(lig_binned[i]), ref_bits);
            }
        }
    }

    // k_proj = 4 fallback path exactness between training and Evaluator.
    miter::Params k4_prm{};
    k4_prm.grow_policy = miter::GrowPolicy::Symmetric;
    k4_prm.max_depth = 4;
    k4_prm.min_data_in_leaf = 1;
    k4_prm.k_proj = 4;
    k4_prm.n_estimators = 3;
    k4_prm.early_stopping_rounds = 0;
    k4_prm.n_jobs = 2;
    k4_prm.random_state = 5;
    const auto k4_res =
        miter::fit_booster(ds, miter::Objective::Regression, y_reg, {}, nullptr, {}, {}, k4_prm);
    std::vector<double> k4_eval(n);
    miter::Evaluator::predict_raw(k4_res.model, X.data(), n, p, false, k4_eval.data());
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(std::bit_cast<std::uint64_t>(k4_eval[i]),
                  std::bit_cast<std::uint64_t>(k4_res.final_train_scores[i]));
    }
}

TEST(SymmetricTreeTest, MixedCategoricalExactnessAndThreadDeterminism) {
    // Mixed numeric + categorical dataset with n = 40000 >= 32768 (triggers chunked OpenMP paths)
    // and deterministic model parity across n_jobs in {1, 2, 4, 8}.
    constexpr std::size_t n = 40000U;
    constexpr std::size_t p_num = 6U;
    std::mt19937_64 rng(902);
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<double> num_cols(p_num * n);
    std::vector<std::int32_t> cat0(n);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p_num; ++j) {
            num_cols[j * n + i] = (i % 41U == 0U && j == 0U) ? kNan : norm(rng);
        }
        cat0[i] = (i % 29U == 0U) ? -1 : static_cast<std::int32_t>(i % 7U);
        const double x1 = num_cols[1U * n + i];
        const double x2 = num_cols[2U * n + i];
        const double cat_eff = (cat0[i] >= 0 && cat0[i] < 3) ? 1.2 : -0.6;
        y[i] = 1.5 * x1 - x2 + cat_eff + 0.1 * norm(rng);
    }

    std::vector<miter::FeatureKind> kinds;
    std::vector<std::string> names;
    std::vector<miter::NumericColumnView> num_cols_views;
    for (std::size_t j = 0; j < p_num; ++j) {
        kinds.push_back(miter::FeatureKind::Numeric);
        names.push_back("x" + std::to_string(j));
        miter::NumericColumnView nv;
        nv.f64 = num_cols.data() + j * n;
        nv.row_stride = 1U;
        num_cols_views.push_back(nv);
    }
    kinds.push_back(miter::FeatureKind::Categorical);
    names.push_back("cat");
    std::vector<miter::CategoricalColumnView> cat_views(1);
    cat_views[0].vocab = {"c0", "c1", "c2", "c3", "c4", "c5", "c6"};
    cat_views[0].indices = cat0.data();

    const auto ds = miter::Dataset::fit_mixed(n, kinds, names, num_cols_views, cat_views);

    std::string ref_json;
    std::vector<double> ref_scores;
    for (const int nj : {1, 2, 4, 8}) {
        miter::Params prm{};
        prm.grow_policy = miter::GrowPolicy::Symmetric;
        prm.max_depth = 6;
        prm.min_data_in_leaf = 1;
        prm.lambda_l2 = 3.0;
        prm.m_mult = 2;
        prm.n_estimators = 4;
        prm.early_stopping_rounds = 0;
        prm.n_jobs = nj;
        prm.random_state = 42;

        auto res =
            miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
        res.model.params.n_jobs = 0;
        const std::string json = miter::model_to_json(res.model);
        if (nj == 1) {
            ref_json = json;
            ref_scores = res.final_train_scores;
        } else {
            EXPECT_EQ(json, ref_json) << "threads=" << nj;
            ASSERT_EQ(res.final_train_scores.size(), ref_scores.size());
            for (std::size_t i = 0; i < n; ++i) {
                ASSERT_EQ(std::bit_cast<std::uint64_t>(res.final_train_scores[i]),
                          std::bit_cast<std::uint64_t>(ref_scores[i]))
                    << "threads=" << nj << " row=" << i;
            }
        }
    }

    // Single-feature chunk-wave determinism check (n_num_act == 1, m == 0).
    std::vector<double> x_single(num_cols.begin(),
                                 num_cols.begin() + static_cast<std::ptrdiff_t>(n));
    const auto ds_single = miter::Dataset::fit_numeric(x_single.data(), n, 1U, false);
    std::string single_ref;
    for (const int nj : {1, 8}) {
        miter::Params prm{};
        prm.grow_policy = miter::GrowPolicy::Symmetric;
        prm.max_depth = 4;
        prm.min_data_in_leaf = 1;
        prm.m_mult = 0;
        prm.n_estimators = 3;
        prm.early_stopping_rounds = 0;
        prm.n_jobs = nj;
        prm.random_state = 9;
        auto res = miter::fit_booster(ds_single, miter::Objective::Regression, y, {}, nullptr, {},
                                      {}, prm);
        res.model.params.n_jobs = 0;
        const std::string json = miter::model_to_json(res.model);
        if (nj == 1) {
            single_ref = json;
        } else {
            EXPECT_EQ(json, single_ref);
        }
    }
}

TEST(SymmetricTreeTest, ObliqueFastBinExactness) {
    using miter::FastDiv64;
    using miter::sym_detail::ObliqueFastBin;
    constexpr std::uint64_t kBins = static_cast<std::uint64_t>(miter::kObliqueBins);
    constexpr std::uint64_t kMaxFastR = (std::uint64_t{1} << 31) - 1U;

    const auto exact_bin = [](std::uint32_t d, std::uint64_t r) -> std::uint8_t {
        return static_cast<std::uint8_t>((static_cast<std::uint64_t>(d) * kBins) / r);
    };

    const auto add_boundary_diffs = [](std::uint64_t r, std::vector<std::uint32_t>& out) {
        out.push_back(0U);
        if (r > 1U) {
            out.push_back(1U);
            out.push_back(static_cast<std::uint32_t>(r - 1U));
        }
        if (r > 2U) {
            out.push_back(2U);
            out.push_back(static_cast<std::uint32_t>(r - 2U));
        }
        for (std::uint64_t k = 1U; k < kBins; ++k) {
            const std::uint64_t num = k * r;
            const std::uint64_t lo = num / kBins;
            const std::uint64_t hi = (num + kBins - 1U) / kBins;
            for (const std::uint64_t center : {lo, hi}) {
                for (int off = -2; off <= 2; ++off) {
                    const std::int64_t cand = static_cast<std::int64_t>(center) + off;
                    if (cand >= 0 && static_cast<std::uint64_t>(cand) < r) {
                        out.push_back(static_cast<std::uint32_t>(cand));
                    }
                }
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    };

    const auto check_range = [&](std::uint64_t r, const std::vector<std::uint32_t>& diffs) {
        FastDiv64 fdiv;
        fdiv.prepare(r);
        ObliqueFastBin bdiv;
        bdiv.init(fdiv);
        const bool expect_fast = (r > kBins) && (r < (std::uint64_t{1} << 31));
        ASSERT_EQ(bdiv.range32 != 0U, expect_fast) << "R=" << r;

        for (const std::uint32_t d : diffs) {
            ASSERT_LT(static_cast<std::uint64_t>(d), r);
            const std::uint8_t ref = exact_bin(d, r);
            const std::uint8_t ref_div64 =
                static_cast<std::uint8_t>(fdiv.div(static_cast<std::uint64_t>(d) * kBins));
            ASSERT_EQ(ref_div64, ref) << "FastDiv64 mismatch R=" << r << " d=" << d;
            ASSERT_EQ(bdiv.bin_diff(d), ref) << "ObliqueFastBin mismatch R=" << r << " d=" << d;
        }

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
        if (expect_fast && !diffs.empty()) {
            const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
            const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
            const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
            const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
            const uint32x4_t v1 = vdupq_n_u32(1U);
            for (std::size_t i = 0U; i < diffs.size(); i += 4U) {
                std::array<std::uint32_t, 4> batch{};
                for (std::size_t lane = 0U; lane < 4U; ++lane) {
                    batch[lane] = diffs[std::min(i + lane, diffs.size() - 1U)];
                }
                const uint32x4_t vd = vld1q_u32(batch.data());
                const uint32x4_t vb =
                    miter::sym_detail::neon_bin4_u32(vd, vM_lo, vM, vR_lo, vR, v1);
                std::array<std::uint32_t, 4> got{};
                vst1q_u32(got.data(), vb);
                for (std::size_t lane = 0U; lane < 4U; ++lane) {
                    ASSERT_EQ(got[lane], static_cast<std::uint32_t>(exact_bin(batch[lane], r)))
                        << "NEON mismatch R=" << r << " d=" << batch[lane];
                }
            }
        }
#endif
    };

    // 1. Exact threshold boundary R = 65 (exhaustive) and small fallback R <= 64 (exhaustive).
    for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                  std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{65}}) {
        std::vector<std::uint32_t> diffs(r);
        for (std::uint64_t d = 0U; d < r; ++d) {
            diffs[d] = static_cast<std::uint32_t>(d);
        }
        check_range(r, diffs);
    }

    // 2. Maximum 31-bit fast-path range R = 2^31 - 1 and 64-bit fallback boundary R >= 2^31.
    for (const std::uint64_t r : {kMaxFastR - 1U, kMaxFastR, std::uint64_t{1} << 31,
                                  (std::uint64_t{1} << 31) + 1U, std::uint64_t{0xFFFFFFFFU}}) {
        std::vector<std::uint32_t> diffs;
        add_boundary_diffs(r, diffs);
        check_range(r, diffs);
    }

    // 3. All powers of two inside the fast path (2^7 .. 2^30) and their +-1 neighbors.
    for (int e = 7; e <= 30; ++e) {
        const std::uint64_t p2 = std::uint64_t{1} << e;
        for (const std::uint64_t r : {p2 - 1U, p2, p2 + 1U}) {
            std::vector<std::uint32_t> diffs;
            add_boundary_diffs(r, diffs);
            check_range(r, diffs);
        }
    }

    // 4. Randomized stress: 4,000,000 (R, d) pairs across 40,000 ranges x 100 diffs per range.
    std::mt19937_64 rng(0xE21F457B1FULL);
    std::vector<std::uint32_t> r_diffs(100U);
    constexpr std::size_t kRandRanges = 40000U;
    for (std::size_t ri = 0U; ri < kRandRanges; ++ri) {
        std::uint64_t r = 65U;
        const std::uint64_t bucket = ri % 3U;
        if (bucket == 0U) {
            r = 65U + (rng() % (kMaxFastR - 64U));
        } else if (bucket == 1U) {
            const int bits = 7 + static_cast<int>(rng() % 25U); // 7..31
            const std::uint64_t hi = std::min(kMaxFastR, (std::uint64_t{1} << bits) - 1U);
            const std::uint64_t lo = std::max(std::uint64_t{65}, std::uint64_t{1} << (bits - 1));
            r = lo + (rng() % (hi - lo + 1U));
        } else {
            r = (ri & 1U) ? (65U + (rng() % 2048U)) : (kMaxFastR - (rng() % 2048U));
        }
        FastDiv64 fdiv;
        fdiv.prepare(r);
        ObliqueFastBin bdiv;
        bdiv.init(fdiv);
        ASSERT_NE(bdiv.range32, 0U) << "R=" << r;

        r_diffs[0] = 0U;
        r_diffs[1] = static_cast<std::uint32_t>(r - 1U);
        for (std::size_t j = 2U; j < 100U; ++j) {
            r_diffs[j] = static_cast<std::uint32_t>(rng() % r);
        }
        for (const std::uint32_t d : r_diffs) {
            const std::uint8_t ref = exact_bin(d, r);
            ASSERT_EQ(bdiv.bin_diff(d), ref) << "rand scalar mismatch R=" << r << " d=" << d;
            ASSERT_EQ(static_cast<std::uint8_t>(fdiv.div(static_cast<std::uint64_t>(d) * kBins)),
                      ref)
                << "rand FastDiv64 mismatch R=" << r << " d=" << d;
        }
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
        const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
        const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
        const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
        const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
        const uint32x4_t v1 = vdupq_n_u32(1U);
        for (std::size_t j = 0U; j < 100U; j += 4U) {
            const uint32x4_t vd = vld1q_u32(&r_diffs[j]);
            const uint32x4_t vb = miter::sym_detail::neon_bin4_u32(vd, vM_lo, vM, vR_lo, vR, v1);
            std::array<std::uint32_t, 4> got{};
            vst1q_u32(got.data(), vb);
            for (std::size_t lane = 0U; lane < 4U; ++lane) {
                ASSERT_EQ(got[lane], static_cast<std::uint32_t>(exact_bin(r_diffs[j + lane], r)))
                    << "rand NEON mismatch R=" << r << " d=" << r_diffs[j + lane];
            }
        }
#endif
    }
}

} // namespace

TEST(SymmetricTree, ReconstructFromSmallChildInPlaceOnPairZero) {
    // Pair 0 with the small child on the right: the large child's slot (hist_f + 0) is the slot
    // the small child's histogram is read from. The loop reads each element before writing it;
    // dst_large must not be declared __restrict there (audit 2026-12-05, SPLIT#4).
    constexpr std::size_t kStride = 5U;
    constexpr std::size_t kPairs = 2U;
    std::vector<miter::HistBin> prev(kPairs * kStride);
    std::vector<miter::HistBin> small(kPairs * kStride);
    for (std::size_t i = 0; i < prev.size(); ++i) {
        small[i] = miter::HistBin{0.25 * static_cast<double>(i), 0.5 + static_cast<double>(i),
                                  static_cast<std::int32_t>(i + 1U)};
        prev[i] = miter::HistBin{small[i].g + 3.0, small[i].h + 2.0 * static_cast<double>(i),
                                 small[i].c + 7};
    }
    // Before reconstruction, the small children's histograms sit in slots 0..n_pairs-1.
    std::vector<miter::HistBin> hist(2U * kPairs * kStride);
    std::copy(small.begin(), small.end(), hist.begin());
    const std::uint8_t small_bit[kPairs] = {1U, 0U};
    miter::sym_detail::reconstruct_sym_hist_from_small(hist.data(), prev.data(), small_bit, kPairs,
                                                       kStride, nullptr);
    for (std::size_t pp = 0; pp < kPairs; ++pp) {
        const std::size_t small_l = 2U * pp + small_bit[pp];
        const std::size_t large_l = 2U * pp + (1U - small_bit[pp]);
        for (std::size_t b = 0; b < kStride; ++b) {
            const auto& s = small[pp * kStride + b];
            const auto& p = prev[pp * kStride + b];
            const auto& hs = hist[small_l * kStride + b];
            const auto& hl = hist[large_l * kStride + b];
            EXPECT_EQ(hs.g, s.g);
            EXPECT_EQ(hs.h, s.h);
            EXPECT_EQ(hs.c, s.c);
            EXPECT_EQ(hl.g, p.g - s.g);
            EXPECT_EQ(hl.h, p.h - s.h);
            EXPECT_EQ(hl.c, p.c - s.c);
        }
    }
}

// Portable setenv / unsetenv for the MITER_EXP_* switches read at workspace preparation.
namespace {
void set_test_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        (void)unsetenv(key); // NOLINT(concurrency-mt-unsafe)
    } else {
        (void)setenv(key, value, 1); // NOLINT(concurrency-mt-unsafe)
    }
#endif
}
} // namespace

// With one oblique direction per level the sampled search (oblique_sample_rows) can only pick that
// direction, so its exact refit on all rows must give the full search's split: the same tree. Held
// for equal-width bins and for MITER_EXP_OBL_QBINS=1, whose refit must bin with the equal-count
// edges of all the level's projections (before the fix it refit with equal-width bins).
TEST(SymmetricTree, SampledObliqueRefitEqualsFullSearchForOneDirection) {
    constexpr std::size_t kN = 6000U;
    constexpr std::size_t kP = 4U;
    std::mt19937_64 rng(11U);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> X(kN * kP);
    std::vector<double> y(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kP; ++j) {
            X[i * kP + j] = std::exp(nd(rng)); // skewed: equal-width and equal-count bins differ
        }
        y[i] = X[i * kP] - X[i * kP + 1] + 0.5 * X[i * kP + 2] * X[i * kP + 3] + 0.3 * nd(rng);
    }
    const auto ds = miter::Dataset::fit_numeric(X.data(), kN, kP, false);
    double mean = 0.0;
    for (const double v : y) {
        mean += v / static_cast<double>(kN);
    }
    std::vector<float> g(kN);
    std::vector<float> h(kN, 1.0F);
    for (std::size_t i = 0; i < kN; ++i) {
        g[i] = static_cast<float>(mean - y[i]);
    }
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 4;
    prm.m_mult = 4;
    prm.n_jobs = 1;
    const auto grow = [&](int sample_rows) {
        prm.oblique_sample_rows = sample_rows;
        miter::TreeWorkspace ws;
        ws.prepare(ds, prm);
        ws.oblique.max_m = 1U;
        ws.oblique.cur_m = 1U;
        std::vector<double> scores(kN, 0.0);
        return miter::grow_tree(ds, g.data(), h.data(), prm, 0U, ws, scores.data());
    };
    for (const char* qb : {"0", "1"}) {
        set_test_env("MITER_EXP_OBL_QBINS", qb);
        const miter::Tree full = grow(0);
        const miter::Tree samp = grow(2000); // stride 3: a 2,000-row sample
        ASSERT_EQ(full.nodes.size(), samp.nodes.size()) << "OBL_QBINS=" << qb;
        std::size_t n_obl = 0U;
        for (std::size_t i = 0; i < full.nodes.size(); ++i) {
            const miter::Node& a = full.nodes[i];
            const miter::Node& b = samp.nodes[i];
            EXPECT_EQ(a.kind, b.kind) << "OBL_QBINS=" << qb << " node " << i;
            EXPECT_EQ(a.feature, b.feature);
            EXPECT_EQ(a.threshold_u16, b.threshold_u16);
            EXPECT_EQ(a.threshold_i32, b.threshold_i32) << "OBL_QBINS=" << qb << " node " << i;
            EXPECT_EQ(a.oblique_weights[0], b.oblique_weights[0]);
            EXPECT_EQ(a.oblique_weights[1], b.oblique_weights[1]);
            EXPECT_EQ(a.nan_go_left, b.nan_go_left);
            EXPECT_EQ(a.leaf_value, b.leaf_value);
            n_obl += (a.kind == miter::NodeKind::Oblique) ? 1U : 0U;
        }
        EXPECT_GT(n_obl, 0U) << "OBL_QBINS=" << qb << ": no oblique split to compare";
    }
    set_test_env("MITER_EXP_OBL_QBINS", nullptr);
}

// MITER_EXP_BRD=wy under bagging (bug 2026-12-15, notes/bug_bp_bagging/): the Westfall-Young
// shadows permute the bag's own rows. Their (g, h) buffers were sized to the bag but written for
// every row (heap overflow; with BRD=bp it crashed), and the permutation drew gradients from
// out-of-bag rows. Now the tree must not depend on the out-of-bag rows' gradients at all.
TEST(SymmetricTree, WyShadowsUnderBaggingUseOnlyTheBag) {
    constexpr std::size_t kN = 400U;
    constexpr std::size_t kP = 4U;
    std::mt19937_64 rng(7U);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> X(kN * kP);
    std::vector<float> g(kN);
    std::vector<float> h(kN, 1.0F);
    for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kP; ++j) {
            X[i * kP + j] = nd(rng);
        }
        g[i] = static_cast<float>(-(X[i * kP] + 0.5 * X[i * kP + 1] + 0.5 * nd(rng)));
    }
    const auto ds = miter::Dataset::fit_numeric(X.data(), kN, kP, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 4;
    prm.m_mult = 0;
    prm.n_jobs = 1;
    prm.lambda_l2 = 1.0;
    prm.bagging_fraction = 0.6;
    set_test_env("MITER_EXP_UGAIN", "pq");
    set_test_env("MITER_EXP_BRD", "wy");
    std::vector<std::uint32_t> oob;
    const auto grow = [&](const std::vector<float>& gg) {
        miter::TreeWorkspace ws;
        ws.prepare(ds, prm);
        std::vector<double> scores(kN, 0.0);
        miter::Tree t = miter::grow_tree(ds, gg.data(), h.data(), prm, 0U, ws, scores.data());
        oob = ws.oob_rows;
        return t;
    };
    const miter::Tree a = grow(g);
    ASSERT_FALSE(oob.empty());
    std::vector<float> g2 = g;
    for (std::size_t i = 0; i < oob.size(); ++i) {
        g2[oob[i]] = (i % 2U == 0U) ? 40.0F : -40.0F; // out-of-bag outliers: no effect wanted
    }
    const miter::Tree b = grow(g2);
    set_test_env("MITER_EXP_BRD", nullptr);
    set_test_env("MITER_EXP_UGAIN", nullptr);
    std::size_t n_split = 0U;
    ASSERT_EQ(a.nodes.size(), b.nodes.size());
    for (std::size_t i = 0; i < a.nodes.size(); ++i) {
        EXPECT_EQ(a.nodes[i].kind, b.nodes[i].kind) << "node " << i;
        EXPECT_EQ(a.nodes[i].feature, b.nodes[i].feature) << "node " << i;
        EXPECT_EQ(a.nodes[i].threshold_u16, b.nodes[i].threshold_u16) << "node " << i;
        EXPECT_EQ(a.nodes[i].leaf_value, b.nodes[i].leaf_value) << "node " << i;
        n_split += (a.nodes[i].kind != miter::NodeKind::Leaf) ? 1U : 0U;
    }
    ASSERT_EQ(a.leaf_values.size(), b.leaf_values.size());
    for (std::size_t i = 0; i < a.leaf_values.size(); ++i) {
        EXPECT_EQ(a.leaf_values[i], b.leaf_values[i]) << "leaf " << i;
    }
    EXPECT_GT(n_split + (a.leaf_values.size() > 1U ? 1U : 0U), 0U) << "the tree has no split";
}
