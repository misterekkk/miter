#include <miter/miter.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"
#include "model/lignum_export.hpp"
#include "model/oblivious.hpp"

namespace nb = nanobind;

namespace {

std::string hello() {
    return "miter " + std::string(miter::version());
}

std::string cpp_version() {
    return std::string(miter::version());
}

std::pair<std::size_t, std::size_t>
array_shape(const nb::ndarray<const double, nb::ndim<2>, nb::device::cpu>& arr) {
    const std::size_t rows = arr.shape(0);
    const std::size_t cols = arr.shape(1);
    nb::gil_scoped_release release;
    return {rows, cols};
}

template <typename T> nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_ndarray_1d(std::vector<T> vec) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    const std::size_t shape[1] = {heap_vec->size()};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap_vec->data(), 1, shape, owner);
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> vec_to_ndarray_2d(std::vector<T> vec, std::size_t rows,
                                                         std::size_t cols) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    const std::size_t shape[2] = {rows, cols};
    const std::int64_t strides[2] = {static_cast<std::int64_t>(cols), 1};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(heap_vec->data(), 2, shape, owner, strides);
}

template <typename T>
nb::ndarray<nb::numpy, T> vec_to_ndarray_outputs(std::vector<T> vec, std::size_t rows,
                                                 std::uint32_t n_outputs) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    if (n_outputs <= 1U) {
        const std::size_t shape[1] = {rows};
        return nb::ndarray<nb::numpy, T>(heap_vec->data(), 1, shape, owner);
    }
    const std::size_t shape[2] = {rows, static_cast<std::size_t>(n_outputs)};
    const std::int64_t strides[2] = {static_cast<std::int64_t>(n_outputs), 1};
    return nb::ndarray<nb::numpy, T>(heap_vec->data(), 2, shape, owner, strides);
}

template <typename FloatT>
std::vector<miter::NumericColumnView>
views_from_2d(const nb::ndarray<const FloatT, nb::ndim<2>, nb::device::cpu>& arr) {
    const std::size_t n_rows = arr.shape(0);
    const std::size_t n_cols = arr.shape(1);
    if (n_rows == 0 || n_cols == 0) {
        throw std::invalid_argument("Input array must have at least 1 row and 1 column");
    }
    const std::int64_t s0 = arr.stride(0);
    const std::int64_t s1 = arr.stride(1);
    if ((n_rows > 1 && s0 <= 0) || (n_cols > 1 && s1 <= 0) || s0 < 0 || s1 < 0) {
        throw std::invalid_argument(
            "Input array must have positive strides; pass np.ascontiguousarray(X)");
    }

    const FloatT* base = arr.data();
    const std::size_t row_stride = (n_rows == 1) ? 1U : static_cast<std::size_t>(s0);
    std::vector<miter::NumericColumnView> views;
    views.reserve(n_cols);
    for (std::size_t j = 0; j < n_cols; ++j) {
        miter::NumericColumnView v;
        const FloatT* col_ptr = base + j * static_cast<std::size_t>(s1);
        if constexpr (std::is_same_v<FloatT, double>) {
            v.f64 = col_ptr;
        } else {
            v.f32 = col_ptr;
        }
        v.row_stride = row_stride;
        views.push_back(v);
    }
    return views;
}

template <typename DataHolder>
nb::ndarray<nb::numpy, const std::int16_t, nb::ndim<2>> make_codes_view(nb::object self) {
    const auto& obj = nb::cast<const DataHolder&>(self);
    const std::size_t rows = obj.n_rows;
    const std::size_t cols = obj.n_num_features;
    const std::size_t shape[2] = {rows, cols};
    const std::int64_t strides[2] = {1, static_cast<std::int64_t>(rows)};
    const std::int16_t* ptr = (cols == 0 || rows == 0) ? nullptr : obj.codes_col_major.data();
    return nb::ndarray<nb::numpy, const std::int16_t, nb::ndim<2>>(ptr, 2, shape, self, strides);
}

template <>
nb::ndarray<nb::numpy, const std::int16_t, nb::ndim<2>>
make_codes_view<miter::Dataset>(nb::object self) {
    const auto& ds = nb::cast<const miter::Dataset&>(self);
    const std::size_t rows = ds.n_rows();
    const std::size_t cols = ds.n_num_features();
    const std::size_t shape[2] = {rows, cols};
    const std::int64_t strides[2] = {1, static_cast<std::int64_t>(rows)};
    const std::int16_t* ptr = (cols == 0 || rows == 0) ? nullptr : ds.codes_col_major().data();
    return nb::ndarray<nb::numpy, const std::int16_t, nb::ndim<2>>(ptr, 2, shape, self, strides);
}

template <typename DataHolder>
nb::ndarray<nb::numpy, std::uint16_t, nb::ndim<2>> make_unsigned_codes(const DataHolder& obj) {
    const std::size_t rows = obj.n_rows;
    const std::size_t cols = obj.n_num_features;
    std::vector<std::uint16_t> u(rows * cols);
    for (std::size_t c = 0; c < cols; ++c) {
        const std::int16_t* col_ptr = obj.codes_col_major.data() + c * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            u[r * cols + c] = miter::Q16Quantizer::to_unsigned_code(col_ptr[r]);
        }
    }
    return vec_to_ndarray_2d(std::move(u), rows, cols);
}

template <>
nb::ndarray<nb::numpy, std::uint16_t, nb::ndim<2>>
make_unsigned_codes<miter::Dataset>(const miter::Dataset& ds) {
    const std::size_t rows = ds.n_rows();
    const std::size_t cols = ds.n_num_features();
    std::vector<std::uint16_t> u(rows * cols);
    const auto& codes = ds.codes_col_major();
    for (std::size_t c = 0; c < cols; ++c) {
        const std::int16_t* col_ptr = codes.data() + c * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            u[r * cols + c] = miter::Q16Quantizer::to_unsigned_code(col_ptr[r]);
        }
    }
    return vec_to_ndarray_2d(std::move(u), rows, cols);
}

template <typename DataHolder>
nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>> make_bins_view(nb::object self) {
    const auto& obj = nb::cast<const DataHolder&>(self);
    const std::size_t rows = obj.n_rows;
    const std::size_t cols = obj.n_features;
    const std::size_t shape[2] = {rows, cols};
    const std::int64_t strides[2] = {1, static_cast<std::int64_t>(rows)};
    const std::uint8_t* ptr = (cols == 0 || rows == 0) ? nullptr : obj.bins_col_major.data();
    return nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>>(ptr, 2, shape, self, strides);
}

template <>
nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>>
make_bins_view<miter::Dataset>(nb::object self) {
    const auto& ds = nb::cast<const miter::Dataset&>(self);
    const std::size_t rows = ds.n_rows();
    const std::size_t cols = ds.n_features();
    const std::size_t shape[2] = {rows, cols};
    const std::int64_t strides[2] = {1, static_cast<std::int64_t>(rows)};
    const std::uint8_t* ptr = (cols == 0 || rows == 0) ? nullptr : ds.bins_col_major().data();
    return nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>>(ptr, 2, shape, self, strides);
}

std::vector<miter::NumericColumnView> extract_num_col_views(const nb::list& num_cols,
                                                            std::size_t n_rows) {
    std::vector<miter::NumericColumnView> views;
    views.reserve(num_cols.size());
    for (nb::handle item : num_cols) {
        nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> arr_f64;
        if (nb::try_cast(item, arr_f64, false)) {
            if (arr_f64.shape(0) != n_rows) {
                throw std::invalid_argument("Numeric column length does not match n_rows");
            }
            const std::int64_t s0 = arr_f64.stride(0);
            if (n_rows > 1 && s0 <= 0) {
                throw std::invalid_argument("Numeric column must have positive stride");
            }
            views.push_back(miter::NumericColumnView{
                arr_f64.data(), nullptr, (n_rows <= 1) ? 1U : static_cast<std::size_t>(s0)});
            continue;
        }
        nb::ndarray<const float, nb::ndim<1>, nb::device::cpu> arr_f32;
        if (nb::try_cast(item, arr_f32, false)) {
            if (arr_f32.shape(0) != n_rows) {
                throw std::invalid_argument("Numeric column length does not match n_rows");
            }
            const std::int64_t s0 = arr_f32.stride(0);
            if (n_rows > 1 && s0 <= 0) {
                throw std::invalid_argument("Numeric column must have positive stride");
            }
            views.push_back(miter::NumericColumnView{
                nullptr, arr_f32.data(), (n_rows <= 1) ? 1U : static_cast<std::size_t>(s0)});
            continue;
        }
        throw std::invalid_argument("Numeric columns must be 1D float64 or float32 CPU arrays");
    }
    return views;
}

std::vector<miter::CategoricalColumnView> extract_cat_col_views(
    std::vector<std::vector<std::string>> vocabs,
    const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
        indices,
    std::size_t n_rows) {
    if (vocabs.size() != indices.size()) {
        throw std::invalid_argument("cat_vocabs and cat_indices length mismatch");
    }
    std::vector<miter::CategoricalColumnView> views;
    views.reserve(vocabs.size());
    for (std::size_t c = 0; c < vocabs.size(); ++c) {
        if (indices[c].shape(0) != n_rows) {
            throw std::invalid_argument("Categorical index array length does not match n_rows");
        }
        miter::CategoricalColumnView view;
        view.vocab = std::move(vocabs[c]);
        view.indices = indices[c].data();
        views.push_back(std::move(view));
    }
    return views;
}

miter::Dataset fit_numeric_f64(const nb::ndarray<const double, nb::ndim<2>, nb::device::cpu>& arr,
                               int max_bin, std::vector<std::string> feature_names, int n_jobs,
                               miter::QuantizerMode quantizer_mode) {
    const std::size_t n_rows = arr.shape(0);
    const std::size_t n_cols = arr.shape(1);
    auto views = views_from_2d(arr);
    std::vector<miter::FeatureKind> kinds(n_cols, miter::FeatureKind::Numeric);
    miter::DataConfig cfg;
    cfg.max_bin = max_bin;
    cfg.n_jobs = n_jobs;
    cfg.quantizer_mode = quantizer_mode;
    nb::gil_scoped_release release;
    return miter::Dataset::fit_mixed(n_rows, std::move(kinds), std::move(feature_names), views, {},
                                     cfg);
}

miter::Dataset fit_numeric_f32(const nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>& arr,
                               int max_bin, std::vector<std::string> feature_names, int n_jobs,
                               miter::QuantizerMode quantizer_mode) {
    const std::size_t n_rows = arr.shape(0);
    const std::size_t n_cols = arr.shape(1);
    auto views = views_from_2d(arr);
    std::vector<miter::FeatureKind> kinds(n_cols, miter::FeatureKind::Numeric);
    miter::DataConfig cfg;
    cfg.max_bin = max_bin;
    cfg.n_jobs = n_jobs;
    cfg.quantizer_mode = quantizer_mode;
    nb::gil_scoped_release release;
    return miter::Dataset::fit_mixed(n_rows, std::move(kinds), std::move(feature_names), views, {},
                                     cfg);
}

miter::Dataset fit_mixed_py(
    std::size_t n_rows, const std::vector<bool>& is_cat, std::vector<std::string> feature_names,
    const nb::list& num_cols, std::vector<std::vector<std::string>> cat_vocabs,
    const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
        cat_indices,
    int max_bin, int min_data_per_group, int max_categories, int n_jobs,
    miter::QuantizerMode quantizer_mode) {
    std::vector<miter::FeatureKind> kinds;
    kinds.reserve(is_cat.size());
    for (const bool flag : is_cat) {
        kinds.push_back(flag ? miter::FeatureKind::Categorical : miter::FeatureKind::Numeric);
    }
    auto num_views = extract_num_col_views(num_cols, n_rows);
    auto cat_views = extract_cat_col_views(std::move(cat_vocabs), cat_indices, n_rows);
    miter::DataConfig cfg;
    cfg.max_bin = max_bin;
    cfg.min_data_per_group = min_data_per_group;
    cfg.max_categories = max_categories;
    cfg.n_jobs = n_jobs;
    cfg.quantizer_mode = quantizer_mode;
    nb::gil_scoped_release release;
    return miter::Dataset::fit_mixed(n_rows, std::move(kinds), std::move(feature_names), num_views,
                                     cat_views, cfg);
}

using F64Vec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

miter::TrainResult fit_booster_py(const miter::Dataset& ds, miter::Objective obj, const F64Vec& y,
                                  std::optional<F64Vec> sample_weight,
                                  const miter::TransformedData* valid_ds,
                                  std::optional<F64Vec> y_valid,
                                  std::optional<F64Vec> valid_sample_weight,
                                  const miter::Params& params,
                                  std::optional<F64Vec> init_score,
                                  std::optional<F64Vec> init_score_valid) {
    const std::span<const double> y_span(y.data(), y.shape(0));
    const std::span<const double> w_span =
        sample_weight ? std::span<const double>(sample_weight->data(), sample_weight->shape(0))
                      : std::span<const double>{};
    const std::span<const double> yv_span =
        y_valid ? std::span<const double>(y_valid->data(), y_valid->shape(0))
                : std::span<const double>{};
    const std::span<const double> wv_span =
        valid_sample_weight
            ? std::span<const double>(valid_sample_weight->data(), valid_sample_weight->shape(0))
            : std::span<const double>{};
    const std::span<const double> is_span =
        init_score ? std::span<const double>(init_score->data(), init_score->shape(0))
                   : std::span<const double>{};
    const std::span<const double> isv_span =
        init_score_valid
            ? std::span<const double>(init_score_valid->data(), init_score_valid->shape(0))
            : std::span<const double>{};

    nb::gil_scoped_release release;
    return miter::fit_booster(ds, obj, y_span, w_span, valid_ds, yv_span, wv_span, params, is_span,
                              isv_span);
}

miter::TrainResult fit_axis_booster_py(const miter::Dataset& ds, miter::Objective obj,
                                       const F64Vec& y, std::optional<F64Vec> sample_weight,
                                       const miter::TransformedData* valid_ds,
                                       std::optional<F64Vec> y_valid,
                                       std::optional<F64Vec> valid_sample_weight,
                                       const miter::Params& params) {
    miter::Params ax = params;
    ax.m_mult = 0;
    return fit_booster_py(ds, obj, y, std::move(sample_weight), valid_ds, std::move(y_valid),
                          std::move(valid_sample_weight), ax, std::nullopt, std::nullopt);
}

/// Threads for a prediction: the caller's n_jobs (the estimator's current value) when given,
/// else the n_jobs the model was trained with.
inline int predict_threads(const miter::Model& model, std::optional<int> n_jobs) noexcept {
    return n_jobs.has_value() ? *n_jobs : model.params.n_jobs;
}

inline std::uint32_t model_output_width(const miter::Model& model) noexcept {
    return (model.objective == miter::Objective::Multiclass && model.n_classes > 1U)
               ? model.n_classes
               : 1U;
}

template <typename FloatT>
nb::ndarray<nb::numpy, double>
predict_raw_py(const miter::Model& model,
               const nb::ndarray<const FloatT, nb::ndim<2>, nb::device::cpu>& arr,
               std::size_t num_iteration, std::optional<int> n_jobs) {
    const std::size_t n_rows = arr.shape(0);
    const std::size_t n_cols = arr.shape(1);
    if (n_cols != model.n_input_features()) {
        throw std::invalid_argument("Feature count mismatch in predict");
    }
    const std::uint32_t k_out = model_output_width(model);
    auto views = views_from_2d(arr);
    std::vector<double> out(n_rows * static_cast<std::size_t>(k_out));
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_raw_views(model, n_rows, views, out.data(), num_iteration,
                                            predict_threads(model, n_jobs));
    }
    return vec_to_ndarray_outputs(std::move(out), n_rows, k_out);
}

template <typename FloatT>
nb::ndarray<nb::numpy, double, nb::ndim<2>>
predict_proba_py(const miter::Model& model,
                 const nb::ndarray<const FloatT, nb::ndim<2>, nb::device::cpu>& arr,
                 std::size_t num_iteration, std::optional<int> n_jobs) {
    const std::size_t n_rows = arr.shape(0);
    const std::size_t n_cols = arr.shape(1);
    if (n_cols != model.n_input_features()) {
        throw std::invalid_argument("Feature count mismatch in predict_proba");
    }
    const std::uint32_t k_out = model_output_width(model);
    const std::size_t proba_cols = (k_out > 1U) ? static_cast<std::size_t>(k_out) : 2U;
    auto views = views_from_2d(arr);
    std::vector<double> raw(n_rows * static_cast<std::size_t>(k_out));
    std::vector<double> proba(n_rows * proba_cols);
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_raw_views(model, n_rows, views, raw.data(), num_iteration,
                                            predict_threads(model, n_jobs));
        if (k_out > 1U) {
            miter::Evaluator::predict_proba_softmax(raw.data(), n_rows, k_out, proba.data());
        } else {
            miter::Evaluator::predict_proba_from_raw(raw.data(), n_rows, proba.data());
        }
    }
    return vec_to_ndarray_2d(std::move(proba), n_rows, proba_cols);
}

nb::ndarray<nb::numpy, double> predict_raw_mixed_py(
    const miter::Model& model, std::size_t n_rows, const nb::list& num_cols,
    std::vector<std::vector<std::string>> cat_vocabs,
    const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
        cat_indices,
    std::size_t num_iteration, std::optional<int> n_jobs) {
    auto num_views = extract_num_col_views(num_cols, n_rows);
    auto cat_views = extract_cat_col_views(std::move(cat_vocabs), cat_indices, n_rows);
    const std::uint32_t k_out = model_output_width(model);
    std::vector<double> out(n_rows * static_cast<std::size_t>(k_out));
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_raw_mixed(model, n_rows, num_views, cat_views, out.data(),
                                            num_iteration, predict_threads(model, n_jobs));
    }
    return vec_to_ndarray_outputs(std::move(out), n_rows, k_out);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> predict_proba_mixed_py(
    const miter::Model& model, std::size_t n_rows, const nb::list& num_cols,
    std::vector<std::vector<std::string>> cat_vocabs,
    const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
        cat_indices,
    std::size_t num_iteration, std::optional<int> n_jobs) {
    auto num_views = extract_num_col_views(num_cols, n_rows);
    auto cat_views = extract_cat_col_views(std::move(cat_vocabs), cat_indices, n_rows);
    const std::uint32_t k_out = model_output_width(model);
    const std::size_t proba_cols = (k_out > 1U) ? static_cast<std::size_t>(k_out) : 2U;
    std::vector<double> raw(n_rows * static_cast<std::size_t>(k_out));
    std::vector<double> proba(n_rows * proba_cols);
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_raw_mixed(model, n_rows, num_views, cat_views, raw.data(),
                                            num_iteration, predict_threads(model, n_jobs));
        if (k_out > 1U) {
            miter::Evaluator::predict_proba_softmax(raw.data(), n_rows, k_out, proba.data());
        } else {
            miter::Evaluator::predict_proba_from_raw(raw.data(), n_rows, proba.data());
        }
    }
    return vec_to_ndarray_2d(std::move(proba), n_rows, proba_cols);
}

// Prediction through lignum (M6): the lignum model is built once from a miter model; raw scores
// equal miter's Evaluator bit for bit (miter/tests: test_lignum_export.cpp,
// test_lignum_predict.py).
struct LignumPredictor {
    miter::LignumModelMeta meta; // feature kinds and categories of the inputs (not the trees)
    lignum::Model lm;
    int n_jobs = 1;
    // A predictor built from oblivious trees (lm.symmetric_only) has no lignum node trees to
    // save: save() builds the full form from the model, which it keeps for that (else empty).
    nb::object model;
    std::size_t num_iteration = 0;
    std::size_t first_round = 0;
};

std::uint32_t meta_output_width(const miter::LignumModelMeta& meta) noexcept {
    return (meta.objective == miter::Objective::Multiclass && meta.n_classes > 1U) ? meta.n_classes
                                                                                   : 1U;
}

/// Optional starting raw scores for a range of rounds (`from`): the output starts as a copy and
/// the range's trees are added to it in order (ranges chained this way equal the whole model).
using RawInit =
    std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>;

std::vector<double> raw_start(const RawInit& from, std::size_t n_values) {
    if (!from.has_value()) {
        return std::vector<double>(n_values);
    }
    if (from->shape(0) != n_values) {
        throw std::invalid_argument("from: expected n_rows * n_outputs raw scores");
    }
    return {from->data(), from->data() + n_values};
}

template <typename FloatT>
nb::ndarray<nb::numpy, double>
lignum_predict_raw_py(const LignumPredictor& lp,
                      const nb::ndarray<const FloatT, nb::ndim<2>, nb::device::cpu>& arr,
                      const RawInit& from, std::optional<int> n_jobs) {
    const std::size_t n_rows = arr.shape(0);
    if (arr.shape(1) != lp.meta.n_features) {
        throw std::invalid_argument("Feature count mismatch in predict");
    }
    const std::uint32_t k_out = meta_output_width(lp.meta);
    auto views = views_from_2d(arr);
    std::vector<double> out = raw_start(from, n_rows * static_cast<std::size_t>(k_out));
    {
        nb::gil_scoped_release release;
        miter::lignum_predict_raw(lp.lm, lp.meta, n_rows, views, {}, out.data(),
                                  n_jobs.value_or(lp.n_jobs), from.has_value());
    }
    return vec_to_ndarray_outputs(std::move(out), n_rows, k_out);
}

nb::ndarray<nb::numpy, double> lignum_predict_raw_mixed_py(
    const LignumPredictor& lp, std::size_t n_rows, const nb::list& num_cols,
    std::vector<std::vector<std::string>> cat_vocabs,
    const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
        cat_indices,
    const RawInit& from, std::optional<int> n_jobs) {
    auto num_views = extract_num_col_views(num_cols, n_rows);
    auto cat_views = extract_cat_col_views(std::move(cat_vocabs), cat_indices, n_rows);
    const std::uint32_t k_out = meta_output_width(lp.meta);
    std::vector<double> out = raw_start(from, n_rows * static_cast<std::size_t>(k_out));
    {
        nb::gil_scoped_release release;
        miter::lignum_predict_raw(lp.lm, lp.meta, n_rows, num_views, cat_views, out.data(),
                                  n_jobs.value_or(lp.n_jobs), from.has_value());
    }
    return vec_to_ndarray_outputs(std::move(out), n_rows, k_out);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> proba_from_raw_py(
    const nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>& raw) {
    const std::size_t n_rows = raw.shape(0);
    std::vector<double> proba(n_rows * 2U);
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_proba_from_raw(raw.data(), n_rows, proba.data());
    }
    return vec_to_ndarray_2d(std::move(proba), n_rows, 2U);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> proba_softmax_from_raw_py(
    const nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>& raw) {
    const std::size_t n_rows = raw.shape(0);
    const std::size_t k_classes = raw.shape(1);
    std::vector<double> proba(n_rows * k_classes);
    {
        nb::gil_scoped_release release;
        miter::Evaluator::predict_proba_softmax(
            raw.data(), n_rows, static_cast<std::uint32_t>(k_classes), proba.data());
    }
    return vec_to_ndarray_2d(std::move(proba), n_rows, k_classes);
}

} // namespace

NB_MODULE(_core, m) {
    m.doc() = "miter C++20 core module";

    m.def("hello", &hello, "Return a greeting with the miter version.");
    m.def("cpp_version", &cpp_version, "Return the miter C++ library version.");
    m.def("has_openmp", &miter::has_openmp, "Return whether miter was built with OpenMP.");
    m.def("openmp_max_threads", &miter::openmp_max_threads,
          "Return the maximum number of OpenMP threads.");
    m.def("lignum_linked", &miter::lignum_linked,
          "Return whether the local lignum library is linked and callable.");
    m.def("lignum_smoke_hash", &miter::lignum_smoke_hash, nb::arg("text"),
          "Compute a deterministic hash via lignum::catboost_hash.");
    m.def("array_shape", &array_shape, nb::arg("arr").noconvert(),
          "Return (rows, cols) for a 2D float64 NumPy array without copying.");

    nb::enum_<miter::Objective>(m, "Objective")
        .value("Regression", miter::Objective::Regression)
        .value("Binary", miter::Objective::Binary)
        .value("Multiclass", miter::Objective::Multiclass);

    nb::enum_<miter::GrowPolicy>(m, "GrowPolicy")
        .value("Leafwise", miter::GrowPolicy::Leafwise)
        .value("Symmetric", miter::GrowPolicy::Symmetric);

    m.attr("CTR_COMPLEXITY_AUTO") = miter::kCtrComplexityAuto;

    nb::enum_<miter::QuantizerMode>(m, "QuantizerMode")
        .value("Linear", miter::QuantizerMode::Linear)
        .value("Quantile", miter::QuantizerMode::Quantile)
        .value("Auto", miter::QuantizerMode::Auto)
        .value("AutoDataset", miter::QuantizerMode::AutoDataset);
    nb::enum_<miter::MulticlassTrees>(m, "MulticlassTrees")
        .value("Auto", miter::MulticlassTrees::Auto)
        .value("PerClass", miter::MulticlassTrees::PerClass)
        .value("Shared", miter::MulticlassTrees::Shared);

    nb::class_<miter::Params>(m, "Params")
        .def(nb::init<>())
        .def_rw("n_estimators", &miter::Params::n_estimators)
        .def_rw("learning_rate", &miter::Params::learning_rate)
        .def_rw("num_leaves", &miter::Params::num_leaves)
        .def_rw("max_depth", &miter::Params::max_depth)
        .def_rw("grow_policy", &miter::Params::grow_policy)
        .def_rw("min_data_in_leaf", &miter::Params::min_data_in_leaf)
        .def_rw("min_sum_hessian_in_leaf", &miter::Params::min_sum_hessian_in_leaf)
        .def_rw("lambda_l2", &miter::Params::lambda_l2)
        .def_rw("min_gain_to_split", &miter::Params::min_gain_to_split)
        .def_rw("max_bin", &miter::Params::max_bin)
        .def_rw("max_cat_to_onehot", &miter::Params::max_cat_to_onehot)
        .def_rw("min_data_per_group", &miter::Params::min_data_per_group)
        .def_rw("max_categories", &miter::Params::max_categories)
        .def_rw("cat_smooth", &miter::Params::cat_smooth)
        .def_rw("cat_l2", &miter::Params::cat_l2)
        .def_rw("max_cat_threshold", &miter::Params::max_cat_threshold)
        .def_rw("m_mult", &miter::Params::m_mult)
        .def_rw("k_proj", &miter::Params::k_proj)
        .def_rw("oblique_max_depth", &miter::Params::oblique_max_depth)
        .def_rw("early_stopping_rounds", &miter::Params::early_stopping_rounds)
        .def_rw("early_stopping_rate", &miter::Params::early_stopping_rate)
        .def_rw("early_stopping_offset", &miter::Params::early_stopping_offset)
        .def_rw("time_limit", &miter::Params::time_limit)
        .def_rw("record_train_loss", &miter::Params::record_train_loss)
        .def_rw("n_jobs", &miter::Params::n_jobs)
        .def_rw("random_state", &miter::Params::random_state)
        .def_rw("feature_fraction", &miter::Params::feature_fraction)
        .def_rw("bagging_fraction", &miter::Params::bagging_fraction)
        .def_rw("extra_trees", &miter::Params::extra_trees)
        .def_rw("oblique_sample_rows", &miter::Params::oblique_sample_rows)
        .def_rw("efb", &miter::Params::efb)
        .def_rw("max_ctr_complexity", &miter::Params::max_ctr_complexity)
        .def_rw("ctr_prior_weight", &miter::Params::ctr_prior_weight)
        .def_rw("ctr_n_permutations", &miter::Params::ctr_n_permutations)
        .def_rw("ctr_max_borders", &miter::Params::ctr_max_borders)
        .def_rw("ctr_min_cardinality", &miter::Params::ctr_min_cardinality)
        .def_rw("ctr_model_size_reg", &miter::Params::ctr_model_size_reg)
        .def_rw("ctr_max_combo_partners", &miter::Params::ctr_max_combo_partners)
        .def_rw("ctr_combo_min_rows", &miter::Params::ctr_combo_min_rows)
        .def_rw("quantizer_mode", &miter::Params::quantizer_mode)
        .def_rw("multiclass_trees", &miter::Params::multiclass_trees)
        .def_rw("honest_min_depth", &miter::Params::honest_min_depth);

    nb::class_<miter::Model>(m, "Model")
        .def_ro("miter_version", &miter::Model::miter_version)
        .def_ro("objective", &miter::Model::objective)
        .def_ro("init_score", &miter::Model::init_score)
        .def_ro("n_classes", &miter::Model::n_classes)
        .def_prop_ro("n_ctr_tables",
                     [](const miter::Model& model) { return model.ctr_tables.size(); })
        .def_prop_ro("n_ctr_projections",
                     [](const miter::Model& model) { return model.ctr_projections.size(); })
        .def_prop_ro("n_quantile_features",
                     [](const miter::Model& model) {
                         std::size_t count = 0U;
                         for (const auto& q : model.quantizers) {
                             if (!q.knots.empty()) {
                                 ++count;
                             }
                         }
                         return count;
                     })
        // A new array that owns its copy: the property's default policy (reference_internal)
        // refuses an ndarray that already has an owner, so every access raised.
        .def_prop_ro(
            "init_scores",
            [](const miter::Model& model) { return vec_to_ndarray_1d(model.init_scores); },
            nb::rv_policy::move)
        .def_ro("learning_rate", &miter::Model::learning_rate)
        // MITER_EXP_QB=dual: Python sees the input features only (the dual copies are internal).
        .def_prop_ro("n_features", [](const miter::Model& m) { return m.n_input_features(); })
        .def_ro("best_iteration", &miter::Model::best_iteration)
        // fix-ctr1: the CTR key chain of the model (0: from h0, saved before; 1: from combine(0,
        // h0)).
        .def_prop_ro("ctr_hash_scheme",
                     [](const miter::Model& m) { return static_cast<int>(m.ctr_hash_scheme); })
        .def_prop_ro("n_trees", [](const miter::Model& m) { return m.trees.size(); })
        .def_prop_ro("shared_rounds", [](const miter::Model& m) { return m.shared_rounds(); })
        .def_prop_ro("n_rounds", [](const miter::Model& m) { return m.n_rounds(); })
        .def_ro("params", &miter::Model::params)
        .def_prop_ro("feature_names",
                     [](const miter::Model& m) {
                         return std::vector<std::string>(
                             m.feature_names.begin(),
                             m.feature_names.begin() +
                                 static_cast<std::ptrdiff_t>(
                                     std::min(m.n_input_features(), m.feature_names.size())));
                     })
        .def_rw("class_labels", &miter::Model::class_labels)
        .def_rw("class_label_type", &miter::Model::class_label_type)
        .def_rw("estimator_params", &miter::Model::estimator_params)
        .def_rw("kernel_prior", &miter::Model::kernel_prior)
        .def_prop_ro("is_categorical",
                     [](const miter::Model& model) {
                         std::vector<bool> flags;
                         flags.reserve(model.feature_kinds.size());
                         for (const std::uint8_t k : model.feature_kinds) {
                             if (flags.size() == model.n_input_features()) {
                                 break;
                             }
                             flags.push_back(k == 1U);
                         }
                         return flags;
                     })
        .def(
            "cat_feature_categories",
            [](const miter::Model& model, std::size_t feature_idx) {
                if (feature_idx >= model.cat_features.size()) {
                    throw nb::index_error("feature index out of range");
                }
                return model.cat_features[feature_idx].categories;
            },
            nb::arg("feature_idx"))
        .def("feature_importances_split",
             [](const miter::Model& model) {
                 return vec_to_ndarray_1d(model.feature_importances_split());
             })
        .def("feature_importances_gain", [](const miter::Model& model) {
            return vec_to_ndarray_1d(model.feature_importances_gain());
        });

    nb::class_<miter::TrainResult>(m, "TrainResult")
        .def_ro("model", &miter::TrainResult::model)
        .def_ro("train_loss", &miter::TrainResult::train_loss)
        .def_ro("valid_loss", &miter::TrainResult::valid_loss)
        .def_ro("es_limit_z", &miter::TrainResult::es_limit_z)
        .def_ro("es_limit_window", &miter::TrainResult::es_limit_window)
        .def_ro("step_lr", &miter::TrainResult::step_lr)
        .def_ro("valid_auc", &miter::TrainResult::valid_auc)
        .def_ro("best_iteration_metric", &miter::TrainResult::best_iteration_metric)
        .def_ro("raw_depth", &miter::TrainResult::raw_depth)
        .def_ro("raw_info", &miter::TrainResult::raw_info)
        .def_ro("keyed_info", &miter::TrainResult::keyed_info)
        .def("final_train_scores", [](const miter::TrainResult& tr) {
            const std::uint32_t k_out = model_output_width(tr.model);
            const std::size_t n_rows =
                tr.final_train_scores.size() / static_cast<std::size_t>(k_out);
            return vec_to_ndarray_outputs(tr.final_train_scores, n_rows, k_out);
        });

    nb::class_<miter::TransformedData>(m, "TransformedData")
        .def_ro("n_rows", &miter::TransformedData::n_rows)
        .def_ro("n_features", &miter::TransformedData::n_features)
        .def_ro("n_num_features", &miter::TransformedData::n_num_features)
        .def("codes", &make_codes_view<miter::TransformedData>)
        .def("unsigned_codes", &make_unsigned_codes<miter::TransformedData>)
        .def("bins", &make_bins_view<miter::TransformedData>);

    nb::class_<miter::Dataset>(m, "Dataset")
        .def_prop_ro("n_rows", &miter::Dataset::n_rows)
        .def_prop_ro("n_features", &miter::Dataset::n_input_features)
        .def_prop_ro("n_num_features", &miter::Dataset::n_num_features)
        .def_prop_ro("n_cat_features", &miter::Dataset::n_cat_features)
        .def_prop_ro("feature_names",
                     [](const miter::Dataset& ds) {
                         return std::vector<std::string>(
                             ds.feature_names().begin(),
                             ds.feature_names().begin() +
                                 static_cast<std::ptrdiff_t>(ds.n_input_features()));
                     })
        .def_prop_ro("is_categorical",
                     [](const miter::Dataset& ds) {
                         std::vector<bool> flags;
                         flags.reserve(ds.n_features());
                         for (const auto k : ds.feature_kinds()) {
                             if (flags.size() == ds.n_input_features()) {
                                 break;
                             }
                             flags.push_back(k == miter::FeatureKind::Categorical);
                         }
                         return flags;
                     })
        .def("codes", &make_codes_view<miter::Dataset>)
        .def("unsigned_codes", &make_unsigned_codes<miter::Dataset>)
        .def("bins", &make_bins_view<miter::Dataset>)
        .def("quantizer_params",
             [](const miter::Dataset& ds) {
                 const std::size_t p_num = ds.n_num_features();
                 std::vector<double> lo(p_num);
                 std::vector<double> scale(p_num);
                 std::vector<std::uint8_t> is_const(p_num);
                 for (std::size_t j = 0; j < p_num; ++j) {
                     const auto& q = ds.quantizer(j);
                     lo[j] = q.lo;
                     scale[j] = q.scale;
                     is_const[j] = q.is_constant ? 1U : 0U;
                 }
                 return std::make_tuple(vec_to_ndarray_1d(std::move(lo)),
                                        vec_to_ndarray_1d(std::move(scale)),
                                        vec_to_ndarray_1d(std::move(is_const)));
             })
        .def("bin_edges",
             [](const miter::Dataset& ds, std::size_t feature_idx) {
                 return vec_to_ndarray_1d(ds.binner(feature_idx).edges);
             })
        .def("num_bins_for_feature", &miter::Dataset::num_bins_for_feature)
        .def(
            "set_row_structure",
            [](miter::Dataset& ds,
               const nb::ndarray<const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>&
                   groups,
               std::uint32_t n_groups,
               const nb::ndarray<const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>&
                   time_rank) {
                std::vector<std::uint32_t> gv(groups.data(), groups.data() + groups.shape(0));
                std::vector<std::uint32_t> tv(time_rank.data(),
                                              time_rank.data() + time_rank.shape(0));
                ds.set_row_structure(std::move(gv), n_groups, std::move(tv));
            },
            nb::arg("groups"), nb::arg("n_groups"), nb::arg("time_rank"),
            "Set fit(groups=) / fit(time=) keys: dense group ids (or an empty array) or dense "
            "time ranks (or an empty array); at most one of the two.")
        .def_prop_ro("n_groups", &miter::Dataset::n_groups)
        .def_prop_ro("n_eras", &miter::Dataset::n_eras)
        .def("cat_categories",
             [](const miter::Dataset& ds, std::size_t feature_idx) {
                 return ds.cat_encoder(feature_idx).categories;
             })
        .def("cat_other_code",
             [](const miter::Dataset& ds, std::size_t feature_idx) {
                 return ds.cat_encoder(feature_idx).other_code();
             })
        .def("cat_missing_code",
             [](const miter::Dataset& ds, std::size_t feature_idx) {
                 return ds.cat_encoder(feature_idx).missing_code();
             })
        .def(
            "transform_numeric_f64",
            [](const miter::Dataset& ds,
               const nb::ndarray<const double, nb::ndim<2>, nb::device::cpu>& arr, int n_jobs) {
                if (ds.n_cat_features() != 0 ||
                    arr.shape(1) != ds.n_num_features() - ds.dual_source().size()) {
                    throw std::invalid_argument("Feature count or kind mismatch in transform");
                }
                const std::size_t n_rows = arr.shape(0);
                auto views = views_from_2d(arr);
                nb::gil_scoped_release release;
                return ds.transform_mixed(n_rows, views, {}, n_jobs);
            },
            nb::arg("arr").noconvert(), nb::arg("n_jobs") = 1)
        .def(
            "transform_numeric_f32",
            [](const miter::Dataset& ds,
               const nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>& arr, int n_jobs) {
                if (ds.n_cat_features() != 0 ||
                    arr.shape(1) != ds.n_num_features() - ds.dual_source().size()) {
                    throw std::invalid_argument("Feature count or kind mismatch in transform");
                }
                const std::size_t n_rows = arr.shape(0);
                auto views = views_from_2d(arr);
                nb::gil_scoped_release release;
                return ds.transform_mixed(n_rows, views, {}, n_jobs);
            },
            nb::arg("arr").noconvert(), nb::arg("n_jobs") = 1)
        .def(
            "transform_mixed",
            [](const miter::Dataset& ds, std::size_t n_rows, const nb::list& num_cols,
               std::vector<std::vector<std::string>> cat_vocabs,
               const std::vector<nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig,
                                             nb::device::cpu>>& cat_indices,
               int n_jobs) {
                auto num_views = extract_num_col_views(num_cols, n_rows);
                auto cat_views = extract_cat_col_views(std::move(cat_vocabs), cat_indices, n_rows);
                nb::gil_scoped_release release;
                return ds.transform_mixed(n_rows, num_views, cat_views, n_jobs);
            },
            nb::arg("n_rows"), nb::arg("num_cols"), nb::arg("cat_vocabs"), nb::arg("cat_indices"),
            nb::arg("n_jobs") = 1);

    m.def("fit_numeric_f64", &fit_numeric_f64, nb::arg("arr").noconvert(), nb::arg("max_bin") = 255,
          nb::arg("feature_names") = std::vector<std::string>{}, nb::arg("n_jobs") = 1,
          nb::arg("quantizer_mode") = miter::QuantizerMode::Linear);
    m.def("fit_numeric_f32", &fit_numeric_f32, nb::arg("arr").noconvert(), nb::arg("max_bin") = 255,
          nb::arg("feature_names") = std::vector<std::string>{}, nb::arg("n_jobs") = 1,
          nb::arg("quantizer_mode") = miter::QuantizerMode::Linear);
    m.def("fit_mixed", &fit_mixed_py, nb::arg("n_rows"), nb::arg("is_cat"),
          nb::arg("feature_names"), nb::arg("num_cols"), nb::arg("cat_vocabs"),
          nb::arg("cat_indices"), nb::arg("max_bin") = 255, nb::arg("min_data_per_group") = 1,
          nb::arg("max_categories") = 253, nb::arg("n_jobs") = 1,
          nb::arg("quantizer_mode") = miter::QuantizerMode::Linear);

    m.def("fit_booster", &fit_booster_py, nb::arg("ds"), nb::arg("objective"), nb::arg("y"),
          nb::arg("sample_weight") = nb::none(), nb::arg("valid_ds") = nb::none(),
          nb::arg("y_valid") = nb::none(), nb::arg("valid_sample_weight") = nb::none(),
          nb::arg("params"), nb::arg("init_score") = nb::none(),
          nb::arg("init_score_valid") = nb::none());

    m.def("fit_axis_booster", &fit_axis_booster_py, nb::arg("ds"), nb::arg("objective"),
          nb::arg("y"), nb::arg("sample_weight") = nb::none(), nb::arg("valid_ds") = nb::none(),
          nb::arg("y_valid") = nb::none(), nb::arg("valid_sample_weight") = nb::none(),
          nb::arg("params"));

    nb::class_<LignumPredictor>(m, "LignumPredictor")
        .def(
            "__init__",
            [](LignumPredictor* self, const miter::Model& model, std::size_t num_iteration,
               std::size_t first_round) {
                miter::LignumModelMeta meta = miter::LignumModelMeta::from_model(model);
                lignum::Model lm;
                // Oblivious trees go to lignum as they are stored (expanded with the opt-out
                // MITER_EXP_COMPACT_TREES=0).
                const bool keep_oblivious = miter::compact_trees_enabled();
                {
                    nb::gil_scoped_release release;
                    lm = miter::to_lignum(model, num_iteration, true, first_round, keep_oblivious);
                }
                nb::object owner = lm.symmetric_only ? nb::find(model) : nb::object();
                new (self) LignumPredictor{std::move(meta),  std::move(lm), model.params.n_jobs,
                                           std::move(owner), num_iteration, first_round};
            },
            nb::arg("model"), nb::arg("num_iteration") = 0, nb::arg("first_round") = 0)
        .def_prop_ro("binned", [](const LignumPredictor& lp) { return lp.lm.binned != nullptr; })
        .def_prop_ro("n_oblique", [](const LignumPredictor& lp) { return lp.lm.n_oblique; })
        .def_prop_ro("n_ctr_tables", [](const LignumPredictor& lp) { return lp.lm.n_ctr_tables; })
        .def(
            "save",
            [](const LignumPredictor& lp, const std::string& path) {
                if (!lp.lm.symmetric_only) {
                    lp.lm.save(path);
                    return;
                }
                if (!lp.model.is_valid()) {
                    throw std::logic_error("LignumPredictor.save: the model is gone");
                }
                const auto& model = nb::cast<const miter::Model&>(lp.model);
                lignum::Model full;
                {
                    nb::gil_scoped_release release;
                    full = miter::to_lignum(model, lp.num_iteration, true, lp.first_round, false);
                }
                full.save(path);
            },
            nb::arg("path"))
        .def_prop_ro("symmetric_only",
                     [](const LignumPredictor& lp) { return lp.lm.symmetric_only; })
        .def("predict_raw_f64", &lignum_predict_raw_py<double>, nb::arg("arr").noconvert(),
             nb::arg("from_raw") = nb::none(), nb::arg("n_jobs") = nb::none())
        .def("predict_raw_f32", &lignum_predict_raw_py<float>, nb::arg("arr").noconvert(),
             nb::arg("from_raw") = nb::none(), nb::arg("n_jobs") = nb::none())
        .def("predict_raw_mixed", &lignum_predict_raw_mixed_py, nb::arg("n_rows"),
             nb::arg("num_cols"), nb::arg("cat_vocabs"), nb::arg("cat_indices"),
             nb::arg("from_raw") = nb::none(), nb::arg("n_jobs") = nb::none());
    m.def("proba_from_raw", &proba_from_raw_py, nb::arg("raw"),
          "Class probabilities [1 - p, p] from raw scores (miter's sigmoid).");
    m.def("proba_softmax_from_raw", &proba_softmax_from_raw_py, nb::arg("raw").noconvert(),
          "Multiclass probabilities from raw margin matrix (n_rows, n_classes) via softmax.");
    // n_jobs: threads for this call; None = the n_jobs the model was trained with.
    m.def("predict_raw_f64", &predict_raw_py<double>, nb::arg("model"), nb::arg("arr").noconvert(),
          nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());
    m.def("predict_raw_f32", &predict_raw_py<float>, nb::arg("model"), nb::arg("arr").noconvert(),
          nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());
    m.def("predict_proba_f64", &predict_proba_py<double>, nb::arg("model"),
          nb::arg("arr").noconvert(), nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());
    m.def("predict_proba_f32", &predict_proba_py<float>, nb::arg("model"),
          nb::arg("arr").noconvert(), nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());
    m.def("predict_raw_mixed", &predict_raw_mixed_py, nb::arg("model"), nb::arg("n_rows"),
          nb::arg("num_cols"), nb::arg("cat_vocabs"), nb::arg("cat_indices"),
          nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());
    m.def("predict_proba_mixed", &predict_proba_mixed_py, nb::arg("model"), nb::arg("n_rows"),
          nb::arg("num_cols"), nb::arg("cat_vocabs"), nb::arg("cat_indices"),
          nb::arg("num_iteration") = 0, nb::arg("n_jobs") = nb::none());

    m.def("model_to_json", &miter::model_to_json, nb::arg("model"), nb::arg("format_version") = 0);
    m.def("model_from_json", &miter::model_from_json, nb::arg("json_text"));
    // Internal (tests and format checks): trees in the full form, the oblivious-form switch.
    m.def("_model_expand_trees", &miter::expand_model_trees, nb::arg("model"));
    m.def("_set_compact_trees", &miter::set_compact_trees_override, nb::arg("value"));
    // For lignum's memory estimate: the most leaves of a tree, and whether LignumPredictor builds
    // the model from oblivious trees (every tree is stored in that form and the opt-out
    // MITER_EXP_COMPACT_TREES=0 is not set).
    m.def(
        "_lignum_shape",
        [](const miter::Model& model) {
            std::uint32_t max_leaves = 1U;
            bool all_oblivious = !model.trees.empty();
            for (const miter::Tree& t : model.trees) {
                max_leaves = std::max(max_leaves, t.n_leaves);
                all_oblivious = all_oblivious && t.oblivious;
            }
            return std::make_pair(max_leaves, all_oblivious && miter::compact_trees_enabled());
        },
        nb::arg("model"));
    m.def("save_model_json", &miter::save_model_json, nb::arg("model"), nb::arg("path"),
          nb::arg("format_version") = 0);
    m.def("load_model_json", &miter::load_model_json, nb::arg("path"));
}
