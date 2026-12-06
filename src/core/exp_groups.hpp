#pragma once

// fit(groups=, time=) (notes/grouped_temporal/DESIGN.md, IMPL_REPORT.md): the statistics that
// depend on the row structure. Every mechanism is off unless the Dataset carries groups / time,
// so a fit without them is unchanged bit for bit.
//
// M3, cluster-robust noise (symmetric trees, MITER_EXP_UGAIN=pq): the pooled-noise model
// Var(g_i) = h_i phi (core/exp_noise.hpp) gets a random intercept per group,
// Cov(g_i, g_j) = h_i h_j tau2 for two rows of the same group, so a node's gradient sum has
//   Var(G_c) = H_c phi + tau2 M_c,   M_c = sum_k sum_{i != j in k and c} h_i h_j
//            = sum_k H_kc^2 - sum_{i in c} h_i^2   (the node's within-group "pair mass").
// This is the model-based (moderated) form of the Liang-Zeger cluster variance sum_k (G_kc)^2,
// exactly as PQ is the moderated form of sum g^2. Singleton groups have M = 0 (the noise is the
// row noise); tau2 = 0 gives PQ back. tau2 is the level's pooled moment estimate
//   tau2 = max(0, sum_l sum_k [R_kl^2 - sum_{i in k, l} r_i^2] / sum_l M_l),
//   r_i = g_i - h_i G_l / H_l, R_kl = sum_{i in k, l} r_i,
// the average within-group residual cross-product per unit pair mass (the ANOVA / DerSimonian-
// Laird estimator of the random-intercept variance on the gradient scale).
//
// A candidate child is a set of histogram bins, so M_c is not additive over bins (a group may
// span several bins). grp_sweep computes per bin, for the bins taken in a given order:
//   dm = M(prefix up to and including the bin) - M(prefix before it),
//   x  = sum_{i in bin} h_i (H_{k(i), leaf} - h_i),
//   z  = sum_{i in bin} h_i H_{k(i), nan bin}   (only with a NaN bin; 0 on the NaN bin),
//   ms = M(the bin alone).
// For a left child L that is a prefix of the order, M_L = sum dm and the right child has
//   M_R = M_leaf - 2 sum_{i in L} h_i (H_{k(i), leaf} - h_i) + M_L = M_leaf - 2 X_L + M_L.
// A NaN bin placed on the left of a prefix [0, b]: M(NaN + [0, b]) = M([0, b]) + ms_nan + 2 Z.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace miter::exp_groups {

// MITER_EXP_GT_ABL (ablation, unset = every mechanism on when groups / time are given): a comma
// list of noctr (no M2 / M4: row-shuffled CTRs), nonoise (no M3), noflip (MAXT's sign flips per
// row instead of per group).
inline bool ablation_has(const char* token) noexcept {
    const char* v = std::getenv("MITER_EXP_GT_ABL"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return false;
    }
    const std::size_t tl = std::strlen(token);
    const char* p = v;
    while (*p != '\0') {
        const char* e = p;
        while (*e != '\0' && *e != ',') {
            ++e;
        }
        if (static_cast<std::size_t>(e - p) == tl && std::strncmp(p, token, tl) == 0) {
            return true;
        }
        p = (*e == ',') ? e + 1 : e;
    }
    return false;
}

// Throws on a token other than noctr / nonoise / noflip.
void validate_ablation_env();

struct GrpBin {
    double dm = 0.0;
    double x = 0.0;
    double z = 0.0;
    double ms = 0.0;
};

// Per-thread scratch of grp_sweep: per-group running sums (size n_groups, kept zero between
// calls through the touched list) and the counting sort of a column's rows by (leaf, bin).
struct GrpScratch {
    std::vector<double> h_leaf;     // H of each group in the current leaf
    std::vector<double> h_nan;      // H of each group in the current leaf's NaN bin
    std::vector<double> h_run;      // running H of each group along the bin order
    std::vector<double> h_bin;      // H of each group in the current bin
    std::vector<std::uint8_t> mark; // 1 = group in touched
    std::vector<std::uint32_t> touched;
    std::vector<std::uint32_t> bucket_start; // (leaves * stride + 1) offsets
    std::vector<std::uint32_t> sorted_t;     // positions t, by (leaf, bin)

    void prepare(std::size_t n_groups, std::size_t n_rows) {
        if (h_leaf.size() < n_groups) {
            h_leaf.assign(n_groups, 0.0);
            h_nan.assign(n_groups, 0.0);
            h_run.assign(n_groups, 0.0);
            h_bin.assign(n_groups, 0.0);
            mark.assign(n_groups, 0U);
        }
        touched.reserve(n_rows);
        sorted_t.resize(n_rows);
    }
};

// The group channels of one column (bin per row, read as col[is_contiguous ? t : rows[t]]) over
// the level's n_leaves leaves: out[l * stride + b] for b < stride. The bins are swept in the order
// order[0..n_order) (nullptr = 0, 1, ..., stride - 1); nan_bin < stride is the NaN bin (its z
// partners; stride = none). grp_seq[t] / h_seq[t]: the group and hessian of position t.
void grp_sweep(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
               bool is_contiguous, const std::uint8_t* leaf_ids, const float* h_seq,
               const std::uint32_t* grp_seq, std::size_t n_leaves, std::size_t stride,
               const std::uint8_t* order, std::size_t n_order, std::size_t nan_bin, GrpScratch& sc,
               GrpBin* out);

// The pair mass M_l of each of the n_leaves leaves and the level's pooled tau2 (0 when there is no
// pair or the cross-products sum to <= 0). g_seq / h_seq / grp_seq by position t, leaf_ids[t].
// leaf_g / leaf_h: the leaves' sums over the same rows.
double level_tau2(const float* g_seq, const float* h_seq, const std::uint32_t* grp_seq,
                  const std::uint8_t* leaf_ids, std::size_t n_root, std::size_t n_leaves,
                  const double* leaf_g, const double* leaf_h, GrpScratch& sc, double* leaf_m);

} // namespace miter::exp_groups
