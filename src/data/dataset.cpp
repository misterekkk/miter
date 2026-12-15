#include "data/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/ctr.hpp"
#include "core/det_math.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

template <typename FloatT>
std::vector<NumericColumnView> make_numeric_views(const FloatT* data, std::size_t n_rows,
                                                  std::size_t n_cols, bool col_major) {
    if (n_rows == 0 || n_cols == 0) {
        throw std::invalid_argument("Dataset requires at least 1 row and 1 feature");
    }
    if (data == nullptr) {
        throw std::invalid_argument("Dataset received null numeric matrix pointer");
    }
    std::vector<NumericColumnView> views;
    views.reserve(n_cols);
    const std::size_t stride = col_major ? 1U : n_cols;
    for (std::size_t j = 0; j < n_cols; ++j) {
        const FloatT* col_ptr = col_major ? (data + j * n_rows) : (data + j);
        NumericColumnView view;
        if constexpr (std::is_same_v<FloatT, double>) {
            view.f64 = col_ptr;
        } else {
            view.f32 = col_ptr;
        }
        view.row_stride = stride;
        views.push_back(view);
    }
    return views;
}

void validate_numeric_views(const std::vector<NumericColumnView>& num_cols) {
    for (const auto& col : num_cols) {
        if (col.row_stride == 0) {
            throw std::invalid_argument("NumericColumnView requires row_stride >= 1");
        }
        if ((col.f64 == nullptr) == (col.f32 == nullptr)) {
            throw std::invalid_argument(
                "NumericColumnView must provide exactly one of f64 or f32 pointer");
        }
    }
}

void extract_numeric_column(const NumericColumnView& col, std::size_t n_rows,
                            std::vector<double>& out) noexcept {
    if (col.f64 != nullptr) {
        if (col.row_stride == 1U) {
            std::copy_n(col.f64, n_rows, out.data());
        } else {
            const double* src = col.f64;
            const std::size_t stride = col.row_stride;
            for (std::size_t i = 0; i < n_rows; ++i) {
                out[i] = src[i * stride];
            }
        }
    } else {
        const float* src = col.f32;
        const std::size_t stride = col.row_stride;
        for (std::size_t i = 0; i < n_rows; ++i) {
            out[i] = static_cast<double>(src[i * stride]);
        }
    }
}

void validate_categorical_views(std::size_t n_rows,
                                const std::vector<CategoricalColumnView>& cat_cols) {
    for (const auto& col : cat_cols) {
        if (n_rows > 0 && col.indices == nullptr) {
            throw std::invalid_argument("CategoricalColumnView received null indices pointer");
        }
    }
}

void fill_cat_hashes(const std::vector<CategoricalColumnView>& cat_cols, std::size_t n_rows,
                     AlignedBuffer<std::uint32_t>& out_hashes) {
    const std::size_t n_cat = cat_cols.size();
    out_hashes.resize(n_rows * n_cat);
    std::uint32_t* dst_base = out_hashes.data();
    for (std::size_t c = 0; c < n_cat; ++c) {
        const auto& vocab = cat_cols[c].vocab;
        std::vector<std::uint32_t> vocab_hashes(vocab.size());
        for (std::size_t v = 0; v < vocab.size(); ++v) {
            vocab_hashes[v] = cat_hash_string(vocab[v]);
        }
        const std::int32_t* src_idx = cat_cols[c].indices;
        std::uint32_t* dst = dst_base + c * n_rows;
        const auto n_vocab = static_cast<std::int32_t>(vocab.size());
        for (std::size_t i = 0; i < n_rows; ++i) {
            const std::int32_t code = src_idx[i];
            dst[i] = (code >= 0 && code < n_vocab) ? vocab_hashes[static_cast<std::size_t>(code)]
                                                   : kMissingCatHash;
        }
    }
}

/// Excess kurtosis (population moments, as scipy.stats.kurtosis) of the finite values; 0 with
/// fewer than 64 finite values or a constant column.
double excess_kurtosis(const std::vector<double>& col) noexcept {
    double sum = 0.0;
    std::size_t n = 0U;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (const double v : col) {
        if (std::isfinite(v)) {
            sum += v;
            ++n;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    if (n < 64U || !(hi > lo)) {
        return 0.0;
    }
    const double mean = sum / static_cast<double>(n);
    double m2 = 0.0;
    double m4 = 0.0;
    for (const double v : col) {
        if (std::isfinite(v)) {
            const double d = (v - mean) * (v - mean);
            m2 += d;
            m4 += d * d;
        }
    }
    m2 /= static_cast<double>(n);
    m4 /= static_cast<double>(n);
    const double k = m2 > 0.0 ? m4 / (m2 * m2) - 3.0 : 0.0;
    if (std::isfinite(k)) {
        return k;
    }
    // Huge values (|v| around 1e77 and beyond): the moments overflowed. Kurtosis does not depend
    // on scale, so compute it again on values mapped into [0, 1] (halved first, so that hi - lo
    // itself cannot overflow). Columns that did not overflow keep the result above, bit for bit.
    const double half_lo = 0.5 * lo;
    const double half_span = 0.5 * hi - half_lo;
    if (!(half_span > 0.0) || !std::isfinite(half_span)) {
        return 0.0;
    }
    const double inv = 1.0 / half_span;
    double mean_z = 0.0;
    for (const double v : col) {
        if (std::isfinite(v)) {
            mean_z += (0.5 * v - half_lo) * inv;
        }
    }
    mean_z /= static_cast<double>(n);
    double z2 = 0.0;
    double z4 = 0.0;
    for (const double v : col) {
        if (std::isfinite(v)) {
            const double z = (0.5 * v - half_lo) * inv - mean_z;
            z2 += z * z;
            z4 += z * z * z * z;
        }
    }
    z2 /= static_cast<double>(n);
    z4 /= static_cast<double>(n);
    const double kz = z2 > 0.0 ? z4 / (z2 * z2) - 3.0 : 0.0;
    return std::isfinite(kz) ? kz : 0.0;
}

/// QuantizerMode::AutoDataset: quantile codes for every numeric column when the median column's
/// log1p(max(excess kurtosis, 0)) is at least kAutoDatasetLogKurtosis, else linear codes.
QuantizerMode resolve_auto_dataset(const std::vector<NumericColumnView>& num_cols,
                                   std::size_t n_rows) {
    constexpr double kAutoDatasetLogKurtosis = 3.0;
    if (num_cols.empty()) {
        return QuantizerMode::Linear;
    }
    std::vector<double> col(n_rows);
    std::vector<double> lk;
    lk.reserve(num_cols.size());
    for (const NumericColumnView& view : num_cols) {
        extract_numeric_column(view, n_rows, col);
        lk.push_back(detm::log1p_safe_det(std::max(excess_kurtosis(col), 0.0)));
    }
    std::sort(lk.begin(), lk.end());
    const std::size_t m = lk.size();
    const double median = (m % 2U == 1U) ? lk[m / 2U] : 0.5 * (lk[m / 2U - 1U] + lk[m / 2U]);
    return median >= kAutoDatasetLogKurtosis ? QuantizerMode::Quantile : QuantizerMode::Linear;
}

/// Whether MITER_EXP_BRD lists one of `toks` (symmetric_tree.cpp validates the whole value; this
/// only looks for the tokens).
bool brd_has_token(std::initializer_list<const char*> toks) {
    const char* v = std::getenv("MITER_EXP_BRD"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr) {
        return false;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        for (const char* t : toks) {
            if (tok == t) {
                return true;
            }
        }
        pos = end + 1U;
    }
    return false;
}

/// MITER_EXP_BRD=oblraw (or the oblfaith bundle): whether the fit keeps its raw numeric values for
/// the oblique whitener.
bool brd_keeps_raw() {
    return brd_has_token({"oblraw", "oblfaith"});
}

/// MITER_EXP_BRD=oblfine: the 24-bit fine codes of numeric columns [0, n_fine) into `out`
/// (column-major, n_rows per column).
void fill_fine_codes(const std::vector<NumericColumnView>& num_cols, std::size_t n_rows,
                     const std::vector<Q16Quantizer>& quantizers, std::size_t n_fine,
                     std::vector<std::int32_t>& out) {
    out.resize(n_rows * n_fine);
    std::vector<double> col_f64(n_rows);
    for (std::size_t j = 0; j < n_fine; ++j) {
        extract_numeric_column(num_cols[j], n_rows, col_f64);
        const Q16Quantizer& q = quantizers[j];
        std::int32_t* dst = out.data() + j * n_rows;
        for (std::size_t i = 0; i < n_rows; ++i) {
            dst[i] = q.encode_fine(col_f64[i]);
        }
    }
}

/// MITER_EXP_QB (research switch, off by default): per-feature automatic choice between linear and
/// quantile codes, label-free. A numeric feature whose linear codes fill `bins` equal-width bins
/// (the oblique projections' 64 bins) very unevenly -- normalized occupancy entropy below `tau` --
/// and that has at least `min_distinct` distinct finite values gets quantile codes; every other
/// feature keeps linear codes. Applies only when quantizer_mode is Linear (the default).
/// Values: unset / "0" = off; "1" = defaults; "tau=T[,bins=B][,min_distinct=M]". The item "dual"
/// (alone or in the list, e.g. "dual,tau=0.5") keeps the linear codes of every feature and adds,
/// for each feature the rule flags, a second feature holding the same raw values with quantile
/// codes, so the split search sees both codings (notes/ugain2/R2_DIAG.md section 4).
struct QbConfig {
    bool on = false;
    bool dual = false;
    double tau = 0.5;
    int bins = 64;
    std::size_t min_distinct = 64U;
};

QbConfig parse_qb_env() {
    QbConfig cfg;
    const char* v = std::getenv("MITER_EXP_QB"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr) {
        return cfg;
    }
    const std::string s(v);
    if (s.empty() || s == "0") {
        return cfg;
    }
    cfg.on = true;
    if (s == "1") {
        return cfg;
    }
    if (s == "dual") {
        cfg.dual = true;
        return cfg;
    }
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t comma = std::min(s.find(',', pos), s.size());
        const std::string item = s.substr(pos, comma - pos);
        if (item == "dual") {
            cfg.dual = true;
            pos = comma + 1U;
            continue;
        }
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("MITER_EXP_QB: expected key=value, got '" + item + "'");
        }
        const std::string key = item.substr(0, eq);
        const std::string val = item.substr(eq + 1U);
        if (key == "tau") {
            cfg.tau = std::stod(val);
        } else if (key == "bins") {
            cfg.bins = std::stoi(val);
        } else if (key == "min_distinct") {
            cfg.min_distinct = static_cast<std::size_t>(std::stoul(val));
        } else {
            throw std::invalid_argument("MITER_EXP_QB: unknown key " + key);
        }
        pos = comma + 1U;
    }
    if (!(cfg.tau >= 0.0 && cfg.tau <= 1.0) || cfg.bins < 2 || cfg.bins > 4096) {
        throw std::invalid_argument("MITER_EXP_QB: tau must be in [0, 1] and bins in [2, 4096]");
    }
    return cfg;
}

/// Normalized entropy (natural log / log(bins)) of the occupancy of `bins` equal-width bins of the
/// linear codes of the finite values; 1 when there are no finite values.
double linear_occupancy_entropy(const std::vector<double>& col, const Q16Quantizer& lin, int bins) {
    std::vector<std::size_t> counts(static_cast<std::size_t>(bins), 0U);
    std::size_t n = 0U;
    const auto nb = static_cast<std::size_t>(bins);
    for (const double v : col) {
        if (std::isfinite(v)) {
            const std::size_t u = lin.encode_u16(v);
            ++counts[(u * nb) / (static_cast<std::size_t>(kQ16MaxCode) + 1U)];
            ++n;
        }
    }
    if (n == 0U) {
        return 1.0;
    }
    double h = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    for (const std::size_t c : counts) {
        if (c > 0U) {
            const double pr = static_cast<double>(c) * inv_n;
            h -= pr * detm::log_det(pr);
        }
    }
    return h / detm::log_det(static_cast<double>(bins));
}

std::size_t count_distinct_finite(const std::vector<double>& col) {
    std::vector<double> vals;
    vals.reserve(col.size());
    for (const double v : col) {
        if (std::isfinite(v)) {
            vals.push_back(v);
        }
    }
    std::sort(vals.begin(), vals.end());
    return static_cast<std::size_t>(std::unique(vals.begin(), vals.end()) - vals.begin());
}

/// Whether MITER_EXP_QB's rule flags a column whose `qmode` quantizer is `q`.
bool qb_flags(const std::vector<double>& col, const Q16Quantizer& q, QuantizerMode qmode,
              const QbConfig& qb) {
    if (!qb.on || qmode != QuantizerMode::Linear || q.is_constant || !q.knots.empty()) {
        return false;
    }
    return linear_occupancy_entropy(col, q, qb.bins) < qb.tau &&
           count_distinct_finite(col) >= qb.min_distinct;
}

/// The quantizer of one numeric column: `qmode`, or the MITER_EXP_QB choice when it is on (not
/// dual) and `qmode` is Linear.
Q16Quantizer fit_column_quantizer(const std::vector<double>& col, QuantizerMode qmode,
                                  const QbConfig& qb) {
    Q16Quantizer q = Q16Quantizer::fit(col, qmode);
    if (qb.dual || !qb_flags(col, q, qmode, qb)) {
        return q;
    }
    return Q16Quantizer::fit(col, QuantizerMode::Quantile);
}

} // namespace

Dataset Dataset::fit_numeric(const double* data, std::size_t n_rows, std::size_t n_cols,
                             bool col_major, const DataConfig& cfg,
                             std::vector<std::string> feature_names) {
    std::vector<FeatureKind> kinds(n_cols, FeatureKind::Numeric);
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return fit_mixed(n_rows, std::move(kinds), std::move(feature_names), views, {}, cfg);
}

Dataset Dataset::fit_numeric(const float* data, std::size_t n_rows, std::size_t n_cols,
                             bool col_major, const DataConfig& cfg,
                             std::vector<std::string> feature_names) {
    std::vector<FeatureKind> kinds(n_cols, FeatureKind::Numeric);
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return fit_mixed(n_rows, std::move(kinds), std::move(feature_names), views, {}, cfg);
}

Dataset Dataset::fit_mixed(std::size_t n_rows, std::vector<FeatureKind> kinds,
                           std::vector<std::string> feature_names,
                           const std::vector<NumericColumnView>& num_cols,
                           const std::vector<CategoricalColumnView>& cat_cols,
                           const DataConfig& cfg) {
    const QbConfig qb = parse_qb_env();
    const std::size_t n_in = kinds.size();
    const auto n_num_in =
        static_cast<std::size_t>(std::count(kinds.begin(), kinds.end(), FeatureKind::Numeric));
    if (!qb.dual || n_rows == 0 || n_num_in == 0U || num_cols.size() != n_num_in ||
        (!feature_names.empty() && feature_names.size() != n_in)) {
        return fit_mixed_core(n_rows, std::move(kinds), std::move(feature_names), num_cols,
                              cat_cols, cfg, 0U);
    }
    // MITER_EXP_QB=dual: append a quantile-coded copy of each flagged numeric feature.
    validate_numeric_views(num_cols);
    const QuantizerMode qmode = cfg.quantizer_mode == QuantizerMode::AutoDataset
                                    ? resolve_auto_dataset(num_cols, n_rows)
                                    : cfg.quantizer_mode;
    if (feature_names.empty()) {
        for (std::size_t f = 0; f < n_in; ++f) {
            feature_names.push_back("f" + std::to_string(f));
        }
    }
    std::vector<NumericColumnView> views = num_cols;
    std::vector<std::size_t> source;
    std::vector<double> col(n_rows);
    std::size_t j = 0;
    for (std::size_t f = 0; f < n_in; ++f) {
        if (kinds[f] != FeatureKind::Numeric) {
            continue;
        }
        extract_numeric_column(num_cols[j], n_rows, col);
        if (qb_flags(col, Q16Quantizer::fit(col, qmode), qmode, qb)) {
            source.push_back(f);
            views.push_back(num_cols[j]);
        }
        ++j;
    }
    for (const std::size_t f : source) {
        kinds.push_back(FeatureKind::Numeric);
        feature_names.push_back(feature_names[f] + "__q");
    }
    Dataset ds = fit_mixed_core(n_rows, std::move(kinds), std::move(feature_names), views, cat_cols,
                                cfg, source.size());
    ds.dual_source_ = std::move(source);
    return ds;
}

Dataset Dataset::fit_mixed_core(std::size_t n_rows, std::vector<FeatureKind> kinds,
                                std::vector<std::string> feature_names,
                                const std::vector<NumericColumnView>& num_cols,
                                const std::vector<CategoricalColumnView>& cat_cols,
                                const DataConfig& cfg, std::size_t n_dual) {
    if (n_rows == 0) {
        throw std::invalid_argument("Dataset::fit requires at least 1 row");
    }
    if (kinds.empty()) {
        throw std::invalid_argument("Dataset::fit requires at least 1 feature");
    }
    if (cfg.max_bin < 2 || cfg.max_bin > 255) {
        throw std::invalid_argument("Dataset::fit requires max_bin in [2, 255]");
    }

    Dataset ds;
    ds.n_rows_ = n_rows;
    ds.n_features_ = kinds.size();
    ds.config_ = cfg;
    ds.feature_kinds_ = std::move(kinds);

    if (feature_names.empty()) {
        ds.feature_names_.reserve(ds.n_features_);
        for (std::size_t f = 0; f < ds.n_features_; ++f) {
            ds.feature_names_.push_back("f" + std::to_string(f));
        }
    } else {
        if (feature_names.size() != ds.n_features_) {
            throw std::invalid_argument("feature_names size must match number of features");
        }
        ds.feature_names_ = std::move(feature_names);
    }

    ds.feature_to_sub_idx_.resize(ds.n_features_);
    for (std::size_t f = 0; f < ds.n_features_; ++f) {
        if (ds.feature_kinds_[f] == FeatureKind::Numeric) {
            ds.feature_to_sub_idx_[f] = ds.num_feature_indices_.size();
            ds.num_feature_indices_.push_back(f);
        } else {
            ds.feature_to_sub_idx_[f] = ds.cat_feature_indices_.size();
            ds.cat_feature_indices_.push_back(f);
        }
    }
    ds.n_num_features_ = ds.num_feature_indices_.size();
    ds.n_cat_features_ = ds.cat_feature_indices_.size();

    if (num_cols.size() != ds.n_num_features_) {
        throw std::invalid_argument("num_cols count does not match numeric features in kinds");
    }
    if (cat_cols.size() != ds.n_cat_features_) {
        throw std::invalid_argument("cat_cols count does not match categorical features in kinds");
    }
    validate_numeric_views(num_cols);
    validate_categorical_views(n_rows, cat_cols);

    if (ds.n_features_ > std::numeric_limits<std::size_t>::max() / n_rows) {
        throw std::overflow_error("Dataset size (n_rows * n_features) overflows size_t");
    }
    ds.quantizers_.resize(ds.n_num_features_);
    ds.binners_.resize(ds.n_num_features_);
    ds.cat_encoders_.resize(ds.n_cat_features_);
    ds.codes_col_major_.resize(n_rows * ds.n_num_features_);
    ds.bins_col_major_.resize(n_rows * ds.n_features_);

    std::int16_t* codes_ptr = ds.codes_col_major_.data();
    std::uint8_t* bins_ptr = ds.bins_col_major_.data();
    const int n_threads = resolve_num_threads(cfg.n_jobs);
    const QuantizerMode qmode = cfg.quantizer_mode == QuantizerMode::AutoDataset
                                    ? resolve_auto_dataset(num_cols, n_rows)
                                    : cfg.quantizer_mode;
    const QbConfig qb = parse_qb_env();
    // MITER_EXP_QB=dual: the last n_dual numeric columns are the copies (quantile codes).
    const std::size_t n_dual_from = ds.n_num_features_ - n_dual;
    // MITER_EXP_BRD=oblraw: the input numeric columns' raw values (not the dual copies).
    if (n_dual_from > 0U && brd_keeps_raw() && n_rows * n_dual_from <= kMaxRawCells) {
        ds.raw_num_.resize(n_rows * n_dual_from);
        ds.n_raw_cols_ = n_dual_from;
    }
    double* const raw_ptr = ds.raw_num_.data();
    const std::size_t n_raw = ds.n_raw_cols_;

    const bool par_num =
        (n_threads > 1) && (ds.n_num_features_ >= 2U) && (n_rows * ds.n_num_features_ >= 50000U);
    if (par_num) {
        std::exception_ptr first_exc;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
        {
            std::vector<double> col_f64;
            std::vector<std::uint16_t> u_col;
            bool ok = true;
            try {
                col_f64.resize(n_rows);
                u_col.resize(n_rows);
            } catch (...) {
                ok = false;
#ifdef _OPENMP
#pragma omp critical
#endif
                if (!first_exc) {
                    first_exc = std::current_exception();
                }
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t j_signed = 0;
                 j_signed < static_cast<std::ptrdiff_t>(ds.n_num_features_); ++j_signed) {
                if (!ok) {
                    continue;
                }
                try {
                    const auto j = static_cast<std::size_t>(j_signed);
                    extract_numeric_column(num_cols[j], n_rows, col_f64);
                    if (j < n_raw) {
                        std::copy(col_f64.begin(), col_f64.end(), raw_ptr + j * n_rows);
                    }
                    ds.quantizers_[j] = j >= n_dual_from
                                            ? Q16Quantizer::fit(col_f64, QuantizerMode::Quantile)
                                            : fit_column_quantizer(col_f64, qmode, qb);
                    const Q16Quantizer& q = ds.quantizers_[j];
                    std::int16_t* dst_code_col = codes_ptr + j * n_rows;
                    for (std::size_t i = 0; i < n_rows; ++i) {
                        const std::uint16_t u = q.encode_u16(col_f64[i]);
                        u_col[i] = u;
                        dst_code_col[i] = Q16Quantizer::to_signed_code(u);
                    }
                    ds.binners_[j] = AxisBinner::fit(u_col, cfg.max_bin);
                    const std::size_t f = ds.num_feature_indices_[j];
                    ds.binners_[j].transform(u_col, bins_ptr + f * n_rows);
                } catch (...) {
                    ok = false;
#ifdef _OPENMP
#pragma omp critical
#endif
                    if (!first_exc) {
                        first_exc = std::current_exception();
                    }
                }
            }
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    } else if (ds.n_num_features_ > 0U) {
        std::vector<double> col_f64(n_rows);
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t j = 0; j < ds.n_num_features_; ++j) {
            extract_numeric_column(num_cols[j], n_rows, col_f64);
            if (j < n_raw) {
                std::copy(col_f64.begin(), col_f64.end(), raw_ptr + j * n_rows);
            }
            ds.quantizers_[j] = j >= n_dual_from
                                    ? Q16Quantizer::fit(col_f64, QuantizerMode::Quantile)
                                    : fit_column_quantizer(col_f64, qmode, qb);
            const Q16Quantizer& q = ds.quantizers_[j];
            std::int16_t* dst_code_col = codes_ptr + j * n_rows;
            for (std::size_t i = 0; i < n_rows; ++i) {
                const std::uint16_t u = q.encode_u16(col_f64[i]);
                u_col[i] = u;
                dst_code_col[i] = Q16Quantizer::to_signed_code(u);
            }
            ds.binners_[j] = AxisBinner::fit(u_col, cfg.max_bin);
            const std::size_t f = ds.num_feature_indices_[j];
            ds.binners_[j].transform(u_col, bins_ptr + f * n_rows);
        }
    }

    for (std::size_t c = 0; c < ds.n_cat_features_; ++c) {
        ds.cat_encoders_[c] = CatEncoder::fit_indexed(
            cat_cols[c].vocab, std::span<const std::int32_t>(cat_cols[c].indices, n_rows),
            cfg.min_data_per_group, cfg.max_categories);
        const std::size_t f = ds.cat_feature_indices_[c];
        ds.cat_encoders_[c].transform_indexed(
            cat_cols[c].vocab, std::span<const std::int32_t>(cat_cols[c].indices, n_rows),
            bins_ptr + f * n_rows);
    }
    fill_cat_hashes(cat_cols, n_rows, ds.cat_hashes_col_major_);

    // MITER_EXP_BRD=oblfine: the input numeric columns' fine codes (not the dual copies).
    if (n_dual_from > 0U && brd_has_token({"oblfine"}) && n_rows * n_dual_from <= kMaxFineCells) {
        fill_fine_codes(num_cols, n_rows, ds.quantizers_, n_dual_from, ds.fine_codes_);
        ds.n_fine_cols_ = n_dual_from;
    }

    return ds;
}

TransformedData Dataset::transform_numeric(const double* data, std::size_t n_rows,
                                           std::size_t n_cols, bool col_major, int n_jobs) const {
    if (n_cat_features_ != 0 || n_cols != n_num_features_ - dual_source_.size()) {
        throw std::invalid_argument("Dataset::transform_numeric feature count/kind mismatch");
    }
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return transform_mixed(n_rows, views, {}, n_jobs);
}

TransformedData Dataset::transform_numeric(const float* data, std::size_t n_rows,
                                           std::size_t n_cols, bool col_major, int n_jobs) const {
    if (n_cat_features_ != 0 || n_cols != n_num_features_ - dual_source_.size()) {
        throw std::invalid_argument("Dataset::transform_numeric feature count/kind mismatch");
    }
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return transform_mixed(n_rows, views, {}, n_jobs);
}

TransformedData Dataset::transform_mixed(std::size_t n_rows,
                                         const std::vector<NumericColumnView>& num_cols_in,
                                         const std::vector<CategoricalColumnView>& cat_cols,
                                         int n_jobs) const {
    if (n_rows == 0) {
        throw std::invalid_argument("Dataset::transform requires at least 1 row");
    }
    // MITER_EXP_QB=dual: the caller passes the input features; the copies read their sources.
    std::vector<NumericColumnView> dual_views;
    if (!dual_source_.empty() && num_cols_in.size() == n_num_features_ - dual_source_.size()) {
        dual_views = num_cols_in;
        for (const std::size_t f : dual_source_) {
            dual_views.push_back(num_cols_in[feature_to_sub_idx_[f]]);
        }
    }
    const std::vector<NumericColumnView>& num_cols =
        dual_source_.empty() ? num_cols_in : dual_views;
    if (num_cols.size() != n_num_features_) {
        throw std::invalid_argument("Dataset::transform numeric feature count mismatch");
    }
    if (cat_cols.size() != n_cat_features_) {
        throw std::invalid_argument("Dataset::transform categorical feature count mismatch");
    }
    validate_numeric_views(num_cols);
    validate_categorical_views(n_rows, cat_cols);

    if (n_features_ > std::numeric_limits<std::size_t>::max() / n_rows) {
        throw std::overflow_error("TransformedData size (n_rows * n_features) overflows size_t");
    }
    TransformedData out;
    out.n_rows = n_rows;
    out.n_num_features = n_num_features_;
    out.n_features = n_features_;
    out.codes_col_major.resize(n_rows * n_num_features_);
    out.bins_col_major.resize(n_rows * n_features_);

    std::int16_t* codes_ptr = out.codes_col_major.data();
    std::uint8_t* bins_ptr = out.bins_col_major.data();
    const int n_threads = resolve_num_threads(n_jobs);

    const bool par_num =
        (n_threads > 1) && (n_num_features_ >= 2U) && (n_rows * n_num_features_ >= 50000U);
    if (par_num) {
        std::exception_ptr first_exc;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
        {
            std::vector<double> col_f64;
            std::vector<std::uint16_t> u_col;
            bool ok = true;
            try {
                col_f64.resize(n_rows);
                u_col.resize(n_rows);
            } catch (...) {
                ok = false;
#ifdef _OPENMP
#pragma omp critical
#endif
                if (!first_exc) {
                    first_exc = std::current_exception();
                }
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t j_signed = 0;
                 j_signed < static_cast<std::ptrdiff_t>(n_num_features_); ++j_signed) {
                if (!ok) {
                    continue;
                }
                try {
                    const auto j = static_cast<std::size_t>(j_signed);
                    extract_numeric_column(num_cols[j], n_rows, col_f64);
                    const Q16Quantizer& q = quantizers_[j];
                    std::int16_t* dst_code_col = codes_ptr + j * n_rows;
                    for (std::size_t i = 0; i < n_rows; ++i) {
                        const std::uint16_t u = q.encode_u16(col_f64[i]);
                        u_col[i] = u;
                        dst_code_col[i] = Q16Quantizer::to_signed_code(u);
                    }
                    const std::size_t f = num_feature_indices_[j];
                    binners_[j].transform(u_col, bins_ptr + f * n_rows);
                } catch (...) {
                    ok = false;
#ifdef _OPENMP
#pragma omp critical
#endif
                    if (!first_exc) {
                        first_exc = std::current_exception();
                    }
                }
            }
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    } else if (n_num_features_ > 0U) {
        std::vector<double> col_f64(n_rows);
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t j = 0; j < n_num_features_; ++j) {
            extract_numeric_column(num_cols[j], n_rows, col_f64);
            const Q16Quantizer& q = quantizers_[j];
            std::int16_t* dst_code_col = codes_ptr + j * n_rows;
            for (std::size_t i = 0; i < n_rows; ++i) {
                const std::uint16_t u = q.encode_u16(col_f64[i]);
                u_col[i] = u;
                dst_code_col[i] = Q16Quantizer::to_signed_code(u);
            }
            const std::size_t f = num_feature_indices_[j];
            binners_[j].transform(u_col, bins_ptr + f * n_rows);
        }
    }

    for (std::size_t c = 0; c < n_cat_features_; ++c) {
        const std::size_t f = cat_feature_indices_[c];
        cat_encoders_[c].transform_indexed(
            cat_cols[c].vocab, std::span<const std::int32_t>(cat_cols[c].indices, n_rows),
            bins_ptr + f * n_rows);
    }
    fill_cat_hashes(cat_cols, n_rows, out.cat_hashes_col_major);

    if (n_fine_cols_ > 0U) { // MITER_EXP_BRD=oblfine: the same fine codes as the training data
        fill_fine_codes(num_cols, n_rows, quantizers_, n_fine_cols_, out.fine_codes_col_major);
        out.n_fine_cols = n_fine_cols_;
    }

    return out;
}

const AxisBinner& Dataset::binner(std::size_t feature_idx) const {
    if (feature_idx >= n_features_ || feature_kinds_[feature_idx] != FeatureKind::Numeric) {
        throw std::out_of_range("Dataset::binner feature index is not a valid numeric feature");
    }
    return binners_[feature_to_sub_idx_[feature_idx]];
}

const CatEncoder& Dataset::cat_encoder(std::size_t feature_idx) const {
    if (feature_idx >= n_features_ || feature_kinds_[feature_idx] != FeatureKind::Categorical) {
        throw std::out_of_range(
            "Dataset::cat_encoder feature index is not a valid categorical feature");
    }
    return cat_encoders_[feature_to_sub_idx_[feature_idx]];
}

std::uint16_t Dataset::num_bins_for_feature(std::size_t feature_idx) const {
    if (feature_idx >= n_features_) {
        throw std::out_of_range("Dataset::num_bins_for_feature index out of range");
    }
    const std::size_t sub_idx = feature_to_sub_idx_[feature_idx];
    if (feature_kinds_[feature_idx] == FeatureKind::Numeric) {
        return binners_[sub_idx].total_bins();
    }
    return cat_encoders_[sub_idx].num_codes();
}

void Dataset::set_row_structure(std::vector<std::uint32_t> groups, std::uint32_t n_groups,
                                std::vector<std::uint32_t> time_rank) {
    if (!groups.empty() && !time_rank.empty()) {
        throw std::invalid_argument("groups and time: pass at most one of the two");
    }
    if (!groups.empty()) {
        if (groups.size() != n_rows_) {
            throw std::invalid_argument("groups: one id per training row is required");
        }
        for (const std::uint32_t gid : groups) {
            if (gid >= n_groups) {
                throw std::invalid_argument("groups: id out of range [0, n_groups)");
            }
        }
    }
    std::uint32_t n_eras = 0U;
    if (!time_rank.empty()) {
        if (time_rank.size() != n_rows_) {
            throw std::invalid_argument("time: one value per training row is required");
        }
        for (const std::uint32_t t : time_rank) {
            n_eras = std::max(n_eras, t + 1U);
        }
    }
    row_groups_ = std::move(groups);
    n_groups_ = row_groups_.empty() ? 0U : n_groups;
    row_time_ = std::move(time_rank);
    n_eras_ = n_eras;
}

} // namespace miter
