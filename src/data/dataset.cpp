#include "data/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/ctr.hpp"
#include "util/exp_env.hpp"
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

/// Distinct non-missing values, non-missing rows and the largest count of one value of a
/// categorical column's training rows.
struct CatColumnStats {
    std::size_t distinct = 0;
    std::size_t non_missing = 0;
    std::size_t max_count = 0;
};

CatColumnStats cat_column_stats(const CategoricalColumnView& col, std::size_t n_rows) {
    std::vector<std::size_t> counts(col.vocab.size(), 0U);
    CatColumnStats st;
    const auto n_vocab = static_cast<std::int32_t>(col.vocab.size());
    for (std::size_t i = 0; i < n_rows; ++i) {
        const std::int32_t code = col.indices[i];
        if (code >= 0 && code < n_vocab) {
            ++counts[static_cast<std::size_t>(code)];
            ++st.non_missing;
        }
    }
    for (const std::size_t c : counts) {
        st.distinct += c > 0U ? 1U : 0U;
        st.max_count = std::max(st.max_count, c);
    }
    return st;
}

/// FREQ codes of rows [0, n_rows): the count of each row's category hash in `table`, quantized.
void freq_codes(const CtrTable& table, const std::uint32_t* hashes, std::size_t n_rows,
                std::vector<double>& col) {
    col.resize(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) {
        col[i] =
            static_cast<double>(lookup_ctr_table(table, static_cast<std::uint64_t>(hashes[i])));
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
        lk.push_back(std::log1p(std::max(excess_kurtosis(col), 0.0)));
    }
    std::sort(lk.begin(), lk.end());
    const std::size_t m = lk.size();
    const double median = (m % 2U == 1U) ? lk[m / 2U] : 0.5 * (lk[m / 2U - 1U] + lk[m / 2U]);
    return median >= kAutoDatasetLogKurtosis ? QuantizerMode::Quantile : QuantizerMode::Linear;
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

    // FREQ features and the IDRULE flags (both label-free, on this fit's training rows).
    ds.n_input_features_ = ds.n_features_;
    const std::size_t n_num_in = ds.n_num_features_;
    std::vector<std::size_t> freq_src_sub; // categorical sub-index of each FREQ feature's source
    const bool want_freq = cfg.freq_features || exp_flag("MITER_EXP_FREQ");
    const bool want_id = cfg.id_rule || exp_flag("MITER_EXP_IDRULE");
    if (want_freq || want_id) {
        if (want_id) {
            ds.cat_id_like_.assign(ds.n_input_features_, 0U);
        }
        for (std::size_t c = 0; c < ds.n_cat_features_; ++c) {
            const CatColumnStats st = cat_column_stats(cat_cols[c], n_rows);
            if (want_freq && st.distinct >= kFreqMinDistinct) {
                freq_src_sub.push_back(c);
            }
            if (want_id && st.distinct >= kIdLikeMinDistinct &&
                static_cast<double>(st.distinct) >
                    kIdLikeMinDistinctRatio * static_cast<double>(st.non_missing) &&
                st.max_count <= kIdLikeMaxCount) {
                ds.cat_id_like_[ds.cat_feature_indices_[c]] = 1U;
            }
        }
    }
    for (const std::size_t c : freq_src_sub) {
        const std::size_t src = ds.cat_feature_indices_[c];
        const std::size_t f = ds.n_features_++;
        ds.feature_kinds_.push_back(FeatureKind::Numeric);
        ds.feature_names_.push_back(ds.feature_names_[src] + "__freq");
        ds.feature_to_sub_idx_.push_back(ds.num_feature_indices_.size());
        ds.num_feature_indices_.push_back(f);
        ds.freq_features_.push_back(FreqFeatureData{src, CtrTable{}});
    }
    ds.n_num_features_ = ds.num_feature_indices_.size();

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

    const bool par_num = (n_threads > 1) && (n_num_in >= 2U) && (n_rows * n_num_in >= 50000U);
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
            for (std::ptrdiff_t j_signed = 0; j_signed < static_cast<std::ptrdiff_t>(n_num_in);
                 ++j_signed) {
                if (!ok) {
                    continue;
                }
                try {
                    const auto j = static_cast<std::size_t>(j_signed);
                    extract_numeric_column(num_cols[j], n_rows, col_f64);
                    ds.quantizers_[j] = Q16Quantizer::fit(col_f64, qmode);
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
    } else if (n_num_in > 0U) {
        std::vector<double> col_f64(n_rows);
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t j = 0; j < n_num_in; ++j) {
            extract_numeric_column(num_cols[j], n_rows, col_f64);
            ds.quantizers_[j] = Q16Quantizer::fit(col_f64, qmode);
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

    // FREQ features: counts of the training rows' category hashes, then quantized and binned as
    // a numeric column (the same mode as the inputs).
    if (!freq_src_sub.empty()) {
        std::vector<double> col_f64;
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t i = 0; i < freq_src_sub.size(); ++i) {
            const std::uint32_t* hashes =
                ds.cat_hashes_col_major_.data() + freq_src_sub[i] * n_rows;
            CtrTable& table = ds.freq_features_[i].table;
            table = build_count_table(hashes, n_rows);
            freq_codes(table, hashes, n_rows, col_f64);
            const std::size_t j = n_num_in + i;
            ds.quantizers_[j] = Q16Quantizer::fit(col_f64, qmode);
            const Q16Quantizer& q = ds.quantizers_[j];
            std::int16_t* dst_code_col = codes_ptr + j * n_rows;
            for (std::size_t r = 0; r < n_rows; ++r) {
                const std::uint16_t u = q.encode_u16(col_f64[r]);
                u_col[r] = u;
                dst_code_col[r] = Q16Quantizer::to_signed_code(u);
            }
            ds.binners_[j] = AxisBinner::fit(u_col, cfg.max_bin);
            ds.binners_[j].transform(u_col, bins_ptr + ds.num_feature_indices_[j] * n_rows);
        }
    }

    return ds;
}

TransformedData Dataset::transform_numeric(const double* data, std::size_t n_rows,
                                           std::size_t n_cols, bool col_major, int n_jobs) const {
    if (n_cat_features_ != 0 || n_cols != n_num_features_) {
        throw std::invalid_argument("Dataset::transform_numeric feature count/kind mismatch");
    }
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return transform_mixed(n_rows, views, {}, n_jobs);
}

TransformedData Dataset::transform_numeric(const float* data, std::size_t n_rows,
                                           std::size_t n_cols, bool col_major, int n_jobs) const {
    if (n_cat_features_ != 0 || n_cols != n_num_features_) {
        throw std::invalid_argument("Dataset::transform_numeric feature count/kind mismatch");
    }
    auto views = make_numeric_views(data, n_rows, n_cols, col_major);
    return transform_mixed(n_rows, views, {}, n_jobs);
}

TransformedData Dataset::transform_mixed(std::size_t n_rows,
                                         const std::vector<NumericColumnView>& num_cols,
                                         const std::vector<CategoricalColumnView>& cat_cols,
                                         int n_jobs) const {
    if (n_rows == 0) {
        throw std::invalid_argument("Dataset::transform requires at least 1 row");
    }
    const std::size_t n_freq = freq_features_.size();
    const std::size_t n_num_in = n_num_features_ - n_freq;
    if (num_cols.size() != n_num_in) {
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

    const bool par_num = (n_threads > 1) && (n_num_in >= 2U) && (n_rows * n_num_in >= 50000U);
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
            for (std::ptrdiff_t j_signed = 0; j_signed < static_cast<std::ptrdiff_t>(n_num_in);
                 ++j_signed) {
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
    } else if (n_num_in > 0U) {
        std::vector<double> col_f64(n_rows);
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t j = 0; j < n_num_in; ++j) {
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

    // FREQ features: the training counts of the rows' category hashes (0 for a category not seen
    // in training), quantized and binned as in training.
    if (n_freq > 0U) {
        std::vector<double> col_f64;
        std::vector<std::uint16_t> u_col(n_rows);
        for (std::size_t i = 0; i < n_freq; ++i) {
            const std::size_t sub = feature_to_sub_idx_[freq_features_[i].source];
            const std::uint32_t* hashes = out.cat_hashes_col_major.data() + sub * n_rows;
            freq_codes(freq_features_[i].table, hashes, n_rows, col_f64);
            const std::size_t j = n_num_in + i;
            const Q16Quantizer& q = quantizers_[j];
            std::int16_t* dst_code_col = codes_ptr + j * n_rows;
            for (std::size_t r = 0; r < n_rows; ++r) {
                const std::uint16_t u = q.encode_u16(col_f64[r]);
                u_col[r] = u;
                dst_code_col[r] = Q16Quantizer::to_signed_code(u);
            }
            binners_[j].transform(u_col, bins_ptr + num_feature_indices_[j] * n_rows);
        }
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

} // namespace miter
