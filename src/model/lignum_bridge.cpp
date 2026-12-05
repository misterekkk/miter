#include "model/lignum_bridge.hpp"

#include <lignum/build.hpp>
#include <lignum/columns.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "core/ctr.hpp"
#include "model/lignum_export.hpp"

namespace miter {

LignumModelMeta LignumModelMeta::from_model(const Model& model) {
    LignumModelMeta meta;
    meta.objective = model.objective;
    meta.n_classes = model.n_classes;
    meta.n_features = model.n_features;
    meta.feature_kinds = model.feature_kinds;
    meta.cat_features = model.cat_features;
    meta.has_ctr = !model.ctr_tables.empty() || !model.freq_features.empty();
    meta.n_freq = model.freq_features.size();
    return meta;
}

namespace {

/// A node of a RawTree as a lignum IR node (its leaf vector, if any, is set by the caller).
/// Numeric split features >= p (FREQ) move to lignum column feature + freq_shift.
void to_lignum_node(const RawNode& r, lignum::ir::Node& n, std::size_t p, std::size_t freq_shift) {
    const auto col = [&](std::uint32_t f) {
        return f >= p ? static_cast<std::uint32_t>(f + freq_shift) : f;
    };
    n.default_right = r.default_right;
    n.left = r.left;
    n.right = r.right;
    n.feature = r.feature;
    switch (r.kind) {
    case RawNode::Kind::Leaf:
        n.kind = lignum::ir::Node::Kind::Leaf;
        n.value = r.value;
        break;
    case RawNode::Kind::Numeric:
        n.kind = lignum::ir::Node::Kind::Numeric;
        n.feature = col(r.feature);
        n.value = r.threshold;
        break;
    case RawNode::Kind::Categorical:
        n.kind = lignum::ir::Node::Kind::Categorical;
        n.categories.assign(r.cat_left_codes.begin(), r.cat_left_codes.end());
        break;
    case RawNode::Kind::Oblique:
        n.kind = lignum::ir::Node::Kind::Oblique;
        n.oblique.k = r.k;
        for (int q = 0; q < 3; ++q) {
            n.oblique.features[q] = col(r.features[q]);
            n.oblique.weights[q] = r.weights[q];
        }
        n.oblique.threshold = r.oblique_threshold;
        break;
    case RawNode::Kind::Ctr:
        n.kind = lignum::ir::Node::Kind::Ctr;
        n.value = r.threshold;
        break;
    }
}

} // namespace

lignum::Model to_lignum(const Model& model, std::size_t num_iteration, bool binned,
                        std::size_t first_round, bool keep_oblivious) {
    const RawForest raw = export_raw_forest(model, num_iteration, first_round, false);
    const std::size_t p = model.n_features;
    const std::size_t n_freq = model.freq_features.size();
    // Hash columns (one per categorical feature) for CTR tables and FREQ features.
    const bool has_ctr = !model.ctr_tables.empty() || n_freq > 0U;
    std::size_t n_cat = 0;
    std::vector<std::size_t> feature_to_cat_idx;
    if (has_ctr) {
        if (model.feature_kinds.size() != p) {
            throw std::invalid_argument("to_lignum: feature_kinds size mismatch");
        }
        feature_to_cat_idx.assign(p, 0U);
        for (std::size_t j = 0; j < p; ++j) {
            if (model.feature_kinds[j] != 0U) {
                feature_to_cat_idx[j] = n_cat++;
            }
        }
    }

    lignum::ir::Forest f;
    if (raw.n_classes > 1U) {
        static_assert(kRawTreeOutputAll == lignum::tree_output::All);
        f.base_scores = raw.init_scores;
        f.tree_outputs = raw.tree_outputs;
        f.transform = lignum::transform::Softmax;
        f.objective = "multiclass";
    } else {
        f.base_score = raw.init_score;
        f.transform = (raw.objective == Objective::Binary) ? lignum::transform::Sigmoid
                                                           : lignum::transform::Identity;
        f.objective = (raw.objective == Objective::Binary) ? "binary" : "regression";
    }
    f.n_features = static_cast<std::uint32_t>(p + n_cat + n_freq);
    f.feature_names = model.feature_names;
    if (has_ctr && !f.feature_names.empty()) {
        f.feature_names.reserve(p + n_cat + n_freq);
        for (std::size_t sub = 0; sub < n_cat; ++sub) {
            f.feature_names.push_back("__ctr_hash_" + std::to_string(sub));
        }
        for (std::size_t i = 0; i < n_freq; ++i) {
            f.feature_names.push_back("__freq_" + std::to_string(i));
        }
    }
    f.source = lignum::model_source::Miter;
    // Categories of training, so that lignum.Model.predict encodes DataFrames as miter does.
    if (model.cat_features.size() == p) {
        auto cats = std::make_shared<lignum::TrainingCategories>();
        cats->by_position = false;
        cats->unseen_is_missing = false;
        for (std::size_t j = 0; j < p; ++j) {
            if (model.feature_kinds.size() != p || model.feature_kinds[j] == 0U) {
                continue;
            }
            cats->features.push_back(static_cast<std::uint32_t>(j));
            auto& list = cats->lists.emplace_back();
            for (const std::string& c : model.cat_features[j].categories) {
                lignum::CategoryValue v;
                v.kind = lignum::CategoryValue::Kind::Text;
                v.text = c;
                list.push_back(std::move(v));
            }
        }
        if (!cats->lists.empty()) {
            f.categories = std::move(cats);
        }
    }
    bool any_oblique = false;
    // A vector tree (shared multiclass round: one structure, K leaf values) becomes one lignum
    // tree with vector leaves: each class still adds its rounds in model order, so raw scores
    // stay equal to miter's evaluator bit for bit.
    const std::size_t K = raw.n_classes;
    const std::size_t n_out = raw.n_trees;
    f.trees.resize(n_out);
    for (std::size_t t = 0; t < n_out; ++t) {
        RawTree rt = export_raw_tree(model, raw.first_tree + t, keep_oblivious);
        if (rt.oblivious) {
            auto& levels = f.trees[t].levels;
            levels.resize(rt.nodes.size());
            for (std::size_t d = 0; d < levels.size(); ++d) {
                any_oblique |= rt.nodes[d].kind == RawNode::Kind::Oblique;
                to_lignum_node(rt.nodes[d], levels[d], p, n_cat);
            }
            f.trees[t].leaves = std::move(rt.leaf_values);
            continue;
        }
        const std::size_t first_leaf =
            rt.nodes.size() - (rt.leaf_values.size() / (K > 0U ? K : 1U));
        auto& nodes = f.trees[t].nodes;
        nodes.resize(rt.nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const RawNode& r = rt.nodes[i];
            lignum::ir::Node& n = nodes[i];
            any_oblique |= r.kind == RawNode::Kind::Oblique;
            to_lignum_node(r, n, p, n_cat);
            if (r.kind == RawNode::Kind::Leaf && !rt.leaf_values.empty()) {
                const double* v = rt.leaf_values.data() + (i - first_leaf) * K;
                n.values.assign(v, v + K);
            }
        }
    }
    if (any_oblique) {
        const std::size_t total_q = has_ctr ? (p + n_cat + n_freq) : raw.quantizers.size();
        f.quantizers.resize(total_q);
        f.quantizer_constant.resize(total_q, 1U);
        f.quantizer_knots.resize(total_q);
        for (std::size_t j = 0; j < raw.quantizers.size(); ++j) {
            f.quantizers[j] =
                lignum::FeatureQuantizer{raw.quantizers[j].lo, raw.quantizers[j].scale};
            f.quantizer_constant[j] = raw.quantizers[j].is_constant ? 1U : 0U;
            f.quantizer_knots[j] = raw.quantizers[j].knots;
        }
        for (std::size_t i = 0; i < n_freq; ++i) {
            const QuantizerInfo& q = model.freq_features[i].quantizer;
            const std::size_t j = p + n_cat + i;
            f.quantizers[j] = lignum::FeatureQuantizer{q.lo, q.scale};
            f.quantizer_constant[j] = q.is_constant ? 1U : 0U;
            f.quantizer_knots[j] = q.knots;
        }
    }
    if (has_ctr) {
        f.ctr_tables.resize(model.ctr_tables.size() + n_freq);
        for (std::size_t ti = 0; ti < model.ctr_tables.size(); ++ti) {
            const CtrTable& src = model.ctr_tables[ti];
            if (src.projection >= model.ctr_projections.size()) {
                throw std::invalid_argument("to_lignum: CTR projection index out of range");
            }
            const CtrProjection& proj = model.ctr_projections[src.projection];
            if (proj.cat_features.empty() || proj.cat_features.size() > 3U) {
                throw std::invalid_argument("to_lignum: CTR projection must have 1..3 columns");
            }
            if (src.mask > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("to_lignum: CTR mask overflows uint32");
            }
            lignum::ir::CtrTable& dst = f.ctr_tables[ti];
            dst.columns.resize(proj.cat_features.size());
            for (std::size_t q = 0; q < proj.cat_features.size(); ++q) {
                const std::uint32_t col = proj.cat_features[q];
                if (col >= p || model.feature_kinds[col] == 0U) {
                    throw std::invalid_argument(
                        "to_lignum: CTR references non-categorical feature");
                }
                dst.columns[q] = static_cast<std::uint32_t>(p + feature_to_cat_idx[col]);
            }
            dst.default_value = src.default_value;
            dst.mask = static_cast<std::uint32_t>(src.mask);
            dst.keys = src.keys;
            dst.slots = src.slots;
            dst.values = src.values;
        }
        // FREQ: table n_ctr + i on the source's hash column fills lignum column p + n_cat + i.
        for (std::size_t i = 0; i < n_freq; ++i) {
            const FreqFeatureInfo& ff = model.freq_features[i];
            if (ff.source >= p || model.feature_kinds[ff.source] == 0U) {
                throw std::invalid_argument("to_lignum: FREQ source is not a categorical feature");
            }
            if (ff.table.mask > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("to_lignum: FREQ table mask overflows uint32");
            }
            const std::size_t ti = model.ctr_tables.size() + i;
            lignum::ir::CtrTable& dst = f.ctr_tables[ti];
            dst.columns = {static_cast<std::uint32_t>(p + feature_to_cat_idx[ff.source])};
            dst.default_value = ff.table.default_value;
            dst.mask = static_cast<std::uint32_t>(ff.table.mask);
            dst.keys = ff.table.keys;
            dst.slots = ff.table.slots;
            dst.values = ff.table.values;
            f.freq_columns.push_back(lignum::FreqColumn{static_cast<std::uint32_t>(p + n_cat + i),
                                                        static_cast<std::uint32_t>(ti)});
        }
    }
    return lignum::build_model(std::move(f), binned);
}

void lignum_predict_raw(const lignum::Model& lm, const LignumModelMeta& meta, std::size_t n_rows,
                        const std::vector<NumericColumnView>& num_cols,
                        const std::vector<CategoricalColumnView>& cat_cols, double* out, int n_jobs,
                        bool from_out) {
    const auto predict_matrix = [&](const double* X, std::size_t n, std::size_t cols, double* dst) {
        if (from_out) {
            lm.predict_raw_from(X, n, cols, dst, n_jobs);
        } else {
            lm.predict_raw(X, n, cols, dst, n_jobs);
        }
    };
    const std::size_t p = meta.n_features;
    if (n_rows == 0U) {
        return;
    }
    if (p == 0U) {
        throw std::invalid_argument("lignum_predict_raw requires at least 1 feature");
    }
    if (out == nullptr) {
        throw std::invalid_argument("lignum_predict_raw received null output pointer");
    }
    if (meta.feature_kinds.size() != p || meta.cat_features.size() != p) {
        throw std::invalid_argument("Model feature metadata size mismatch");
    }
    const std::size_t k_out = (meta.objective == Objective::Multiclass && meta.n_classes > 1U)
                                  ? static_cast<std::size_t>(meta.n_classes)
                                  : 1U;
    const bool has_ctr = meta.has_ctr;
    struct Col {
        bool is_cat = false;
        std::size_t sub = 0;
        std::vector<std::uint8_t> vocab_to_code;  // categorical
        std::vector<std::uint32_t> vocab_to_hash; // 32-bit string hashes for CTR
        std::uint8_t missing = 1U;
    };
    std::vector<Col> cols(p);
    std::vector<std::size_t> cat_sub_to_feat;
    std::size_t n_num = 0;
    std::size_t n_cat = 0;
    for (std::size_t f = 0; f < p; ++f) {
        if (meta.feature_kinds[f] == 0U) {
            cols[f].sub = n_num++;
            continue;
        }
        cols[f].is_cat = true;
        cols[f].sub = n_cat++;
        cat_sub_to_feat.push_back(f);
    }
    if (num_cols.size() != n_num || cat_cols.size() != n_cat) {
        throw std::invalid_argument("Feature count mismatch in predict");
    }
    const std::size_t stride = has_ctr ? (p + n_cat + meta.n_freq) : p;
    if (lm.n_features != stride) {
        throw std::invalid_argument("lignum model feature count mismatch");
    }
    for (std::size_t f = 0; f < p; ++f) {
        if (!cols[f].is_cat) {
            continue;
        }
        const auto& cats = meta.cat_features[f].categories;
        const auto other = static_cast<std::uint8_t>(cats.size());
        cols[f].missing = static_cast<std::uint8_t>(cats.size() + 1U);
        std::unordered_map<std::string_view, std::uint8_t> map;
        map.reserve(cats.size());
        for (std::size_t k = 0; k < cats.size(); ++k) {
            map.emplace(std::string_view(cats[k]), static_cast<std::uint8_t>(k));
        }
        const auto& col = cat_cols[cols[f].sub];
        if (col.indices == nullptr) {
            throw std::invalid_argument("CategoricalColumnView received null indices pointer");
        }
        cols[f].vocab_to_code.assign(col.vocab.size(), other);
        if (has_ctr) {
            cols[f].vocab_to_hash.resize(col.vocab.size());
        }
        for (std::size_t v = 0; v < col.vocab.size(); ++v) {
            if (const auto it = map.find(std::string_view(col.vocab[v])); it != map.end()) {
                cols[f].vocab_to_code[v] = it->second;
            }
            if (has_ctr) {
                cols[f].vocab_to_hash[v] = cat_hash_string(col.vocab[v]);
            }
        }
    }

    // Fast path 1: a C-contiguous float64 matrix of a numeric model goes to lignum as it is.
    if (n_cat == 0U && !has_ctr) {
        bool contiguous = true;
        for (std::size_t j = 0; j < p && contiguous; ++j) {
            contiguous = num_cols[j].f64 != nullptr && num_cols[j].f64 == num_cols[0].f64 + j &&
                         (n_rows == 1U || num_cols[j].row_stride == p);
        }
        if (contiguous) {
            predict_matrix(num_cols[0].f64, n_rows, p, out);
            return;
        }
    }

    // Fast path 2: columnar streaming directly into lignum's binned kernel (zero row-major
    // transpose/copy; column reads run in parallel across OpenMP chunks).
    constexpr std::size_t kMinRowsForColumnar = 64U;
    if (lm.binned != nullptr && n_rows >= kMinRowsForColumnar) {
        class MiterColumnSource final : public lignum::ColumnSource {
        public:
            MiterColumnSource(std::size_t p_in, const std::vector<Col>& cols_in,
                              const std::vector<std::size_t>& cat_sub_to_feat_in,
                              const std::vector<NumericColumnView>& num_cols_in,
                              const std::vector<CategoricalColumnView>& cat_cols_in) noexcept
                : p_(p_in), cols_(cols_in), cat_sub_to_feat_(cat_sub_to_feat_in),
                  num_cols_(num_cols_in), cat_cols_(cat_cols_in) {}

            void read(std::size_t column, std::size_t begin, std::size_t count,
                      double* dst) const override {
                if (column < p_) {
                    const Col& c = cols_[column];
                    if (!c.is_cat) {
                        const NumericColumnView& v = num_cols_[c.sub];
                        if (v.f64 != nullptr) {
                            if (v.row_stride == 1U) {
                                std::memcpy(dst, v.f64 + begin, count * sizeof(double));
                            } else {
                                const double* src = v.f64 + begin * v.row_stride;
                                const std::size_t rs = v.row_stride;
                                for (std::size_t r = 0; r < count; ++r) {
                                    dst[r] = src[r * rs];
                                }
                            }
                        } else if (v.row_stride == 1U) {
                            const float* src = v.f32 + begin;
                            for (std::size_t r = 0; r < count; ++r) {
                                dst[r] = static_cast<double>(src[r]);
                            }
                        } else {
                            const float* src = v.f32 + begin * v.row_stride;
                            const std::size_t rs = v.row_stride;
                            for (std::size_t r = 0; r < count; ++r) {
                                dst[r] = static_cast<double>(src[r * rs]);
                            }
                        }
                    } else {
                        const CategoricalColumnView& v = cat_cols_[c.sub];
                        const std::size_t vocab_sz = c.vocab_to_code.size();
                        const std::uint8_t* map_code = c.vocab_to_code.data();
                        const std::uint8_t miss = c.missing;
                        const std::int32_t* indices = v.indices + begin;
                        for (std::size_t r = 0; r < count; ++r) {
                            const std::int32_t idx = indices[r];
                            const std::uint8_t code =
                                (idx < 0 || static_cast<std::size_t>(idx) >= vocab_sz)
                                    ? miss
                                    : map_code[static_cast<std::size_t>(idx)];
                            dst[r] = static_cast<double>(code);
                        }
                    }
                } else if (column - p_ >= cat_sub_to_feat_.size()) {
                    // FREQ columns: lignum fills them from the hash columns (never read here).
                    std::fill_n(dst, count, std::numeric_limits<double>::quiet_NaN());
                } else {
                    const std::size_t f = cat_sub_to_feat_[column - p_];
                    const Col& c = cols_[f];
                    const CategoricalColumnView& v = cat_cols_[c.sub];
                    const std::size_t vocab_sz = c.vocab_to_hash.size();
                    const std::uint32_t* map_hash = c.vocab_to_hash.data();
                    const std::int32_t* indices = v.indices + begin;
                    for (std::size_t r = 0; r < count; ++r) {
                        const std::int32_t idx = indices[r];
                        const std::uint32_t h =
                            (idx >= 0 && static_cast<std::size_t>(idx) < vocab_sz)
                                ? map_hash[static_cast<std::size_t>(idx)]
                                : kMissingCatHash;
                        dst[r] = static_cast<double>(h);
                    }
                }
            }

        private:
            std::size_t p_;
            const std::vector<Col>& cols_;
            const std::vector<std::size_t>& cat_sub_to_feat_;
            const std::vector<NumericColumnView>& num_cols_;
            const std::vector<CategoricalColumnView>& cat_cols_;
        };

        const MiterColumnSource source(p, cols, cat_sub_to_feat, num_cols, cat_cols);
        if (from_out) {
            lignum::predict_columns_raw_from(lm, source, n_rows, stride, out, n_jobs);
        } else {
            lignum::predict_columns(lm, source, n_rows, stride, out, true, n_jobs,
                                    lignum::Strategy::Auto);
        }
        return;
    }

    // Fallback for tiny batches (< 64 rows) or non-binned models: bounded-memory row-major blocks
    // (<= ~4 MiB even for wide datasets with thousands of features).
    constexpr std::size_t kTargetBufDoubles = 524288U; // 4 MiB
    const std::size_t kBlock = std::clamp<std::size_t>(
        kTargetBufDoubles / std::max<std::size_t>(stride, 1U), 256U, 65536U);
    // FREQ columns (after the hash columns) stay NaN here: lignum fills them.
    std::vector<double> buf(std::min(kBlock, n_rows) * stride,
                            std::numeric_limits<double>::quiet_NaN());
    for (std::size_t base = 0; base < n_rows; base += kBlock) {
        const std::size_t blk = std::min(kBlock, n_rows - base);
        for (std::size_t f = 0; f < p; ++f) {
            const Col& c = cols[f];
            if (!c.is_cat) {
                const NumericColumnView& v = num_cols[c.sub];
                for (std::size_t r = 0; r < blk; ++r) {
                    const std::size_t i = (base + r) * v.row_stride;
                    buf[r * stride + f] =
                        (v.f64 != nullptr) ? v.f64[i] : static_cast<double>(v.f32[i]);
                }
            } else {
                const CategoricalColumnView& v = cat_cols[c.sub];
                const std::size_t vocab_sz = c.vocab_to_code.size();
                if (has_ctr) {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const std::int32_t idx = v.indices[base + r];
                        const bool valid = idx >= 0 && static_cast<std::size_t>(idx) < vocab_sz;
                        const std::uint8_t code =
                            valid ? c.vocab_to_code[static_cast<std::size_t>(idx)] : c.missing;
                        const std::uint32_t h = valid
                                                    ? c.vocab_to_hash[static_cast<std::size_t>(idx)]
                                                    : kMissingCatHash;
                        buf[r * stride + f] = static_cast<double>(code);
                        buf[r * stride + p + c.sub] = static_cast<double>(h);
                    }
                } else {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const std::int32_t idx = v.indices[base + r];
                        const std::uint8_t code =
                            (idx < 0 || static_cast<std::size_t>(idx) >= vocab_sz)
                                ? c.missing
                                : c.vocab_to_code[static_cast<std::size_t>(idx)];
                        buf[r * stride + f] = static_cast<double>(code);
                    }
                }
            }
        }
        predict_matrix(buf.data(), blk, stride, out + base * k_out);
    }
}

void lignum_predict_raw(const lignum::Model& lm, const Model& model, std::size_t n_rows,
                        const std::vector<NumericColumnView>& num_cols,
                        const std::vector<CategoricalColumnView>& cat_cols, double* out, int n_jobs,
                        bool from_out) {
    lignum_predict_raw(lm, LignumModelMeta::from_model(model), n_rows, num_cols, cat_cols, out,
                       n_jobs, from_out);
}

} // namespace miter
