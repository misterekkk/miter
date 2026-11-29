// libFuzzer target for miter's model files (JSON, what save_model / pickling write), built with
// AddressSanitizer and UndefinedBehaviorSanitizer (tests/fuzz/CMakeLists.txt), so any
// out-of-bounds access, use after free or undefined behaviour is a crash. Every input must be
// rejected with an exception, or load and predict safely; and a loaded model must be consistent:
//   - written as JSON again, it loads and predicts the same, bit for bit;
//   - when lignum takes it (to_lignum, binned and direct kernels), lignum predicts what miter's
//     evaluator predicts, and the same again after a round trip through lignum's .bin file.
// Modelled on lignum's tests/fuzz/fuzz_load.cpp. Run: tests/fuzz/README.md.
#include <miter/model.hpp>

#include <lignum/lignum.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"

namespace {

constexpr std::size_t kRows = 9;
constexpr std::size_t kMaxFeatures = 64; // models needing more columns are only loaded
constexpr std::size_t kMaxOutputs = 256; // multiclass models with more classes are only loaded

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "miter fuzz: %s\n", what);
    std::abort();
}

// Bit-identical, NaN equal to NaN.
bool same(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i]))) ||
            std::signbit(a[i]) != std::signbit(b[i])) {
            return false;
        }
    }
    return true;
}

std::size_t outputs(const miter::Model& m) {
    return (m.objective == miter::Objective::Multiclass && m.n_classes > 1U) ? m.n_classes : 1U;
}

// Rows that reach every kind of split: NaN, zeros, signed zero, huge and tiny values, and for
// categorical columns the model's own categories, an unseen one and missing values.
struct Inputs {
    std::vector<std::vector<double>> numeric;       // one column per numeric feature
    std::vector<std::vector<std::string>> vocab;    // per categorical feature
    std::vector<std::vector<std::int32_t>> indices; // per categorical feature
    std::vector<miter::NumericColumnView> num_views;
    std::vector<miter::CategoricalColumnView> cat_views;
};

Inputs inputs(const miter::Model& m) {
    static const double values[] = {
        0.0,  -0.0,   1.0, 2.5, -1.0, std::numeric_limits<double>::quiet_NaN(),
        1e30, -1e-36, 7.0, 0.5, 63.0, std::numeric_limits<double>::infinity()};
    Inputs in;
    for (std::size_t f = 0; f < m.n_features; ++f) {
        if (m.feature_kinds[f] == 0U) {
            auto& col = in.numeric.emplace_back(kRows);
            for (std::size_t i = 0; i < kRows; ++i) {
                col[i] = values[(i * 7 + f * 3) % (sizeof(values) / sizeof(values[0]))];
            }
            continue;
        }
        auto& vocab = in.vocab.emplace_back(m.cat_features[f].categories);
        vocab.emplace_back("never seen in training");
        auto& idx = in.indices.emplace_back(kRows);
        for (std::size_t i = 0; i < kRows; ++i) {
            idx[i] = (i % 4 == 3) ? -1 : static_cast<std::int32_t>((i + f) % vocab.size());
        }
    }
    for (const auto& col : in.numeric) {
        in.num_views.push_back({col.data(), nullptr, 1});
    }
    for (std::size_t c = 0; c < in.vocab.size(); ++c) {
        in.cat_views.push_back({in.vocab[c], in.indices[c].data()});
    }
    return in;
}

// Raw scores of the evaluator, or nullopt when it rejects the input.
std::optional<std::vector<double>> evaluate(const miter::Model& m, const Inputs& in) {
    std::vector<double> out(kRows * outputs(m));
    try {
        miter::Evaluator::predict_raw_mixed(m, kRows, in.num_views, in.cat_views, out.data(), 0, 1);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return out;
}

std::string temp_path(const char* suffix) {
    static const std::string base =
        (std::filesystem::temp_directory_path() / ("miter_fuzz_" + std::to_string(getpid())))
            .string();
    return base + suffix;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    miter::Model model;
    try {
        model = miter::model_from_json(text);
    } catch (const std::exception&) {
        return 0; // rejected: fine
    }

    // A model that loaded must survive its own format unchanged.
    std::string again;
    try {
        again = miter::model_to_json(model);
    } catch (const std::exception&) {
        fail("a loaded model could not be written as JSON");
    }
    miter::Model reloaded;
    try {
        reloaded = miter::model_from_json(again);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "reload error: %s\n", e.what());
        fail("a model written as JSON could not be loaded");
    }

    if (model.n_features > kMaxFeatures || outputs(model) > kMaxOutputs ||
        model.feature_kinds.size() != model.n_features ||
        model.cat_features.size() != model.n_features) {
        return 0;
    }
    const Inputs in = inputs(model);
    const auto ref = evaluate(model, in);
    if (!ref) {
        return 0;
    }
    const auto ref_again = evaluate(reloaded, in);
    if (!ref_again || !same(*ref, *ref_again)) {
        fail("the model written as JSON predicts differently");
    }

    for (const bool binned : {true, false}) {
        std::optional<lignum::Model> lm;
        try {
            lm = miter::to_lignum(model, 0, binned);
        } catch (const std::exception&) {
            continue; // lignum validates more strictly; miter then predicts itself
        }
        std::vector<double> got(ref->size());
        try {
            miter::lignum_predict_raw(*lm, model, kRows, in.num_views, in.cat_views, got.data(), 1);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "lignum error: %s\n", e.what());
            fail("lignum rejected rows miter's evaluator predicts");
        }
        if (!same(got, *ref)) {
            fail(binned ? "lignum's binned kernel differs from miter's evaluator"
                        : "lignum's direct kernel differs from miter's evaluator");
        }
        const std::string bin = temp_path(".bin");
        try {
            lm->save(bin);
            const lignum::Model loaded = lignum::load(bin, "auto", binned);
            std::vector<double> again_out(ref->size());
            miter::lignum_predict_raw(loaded, model, kRows, in.num_views, in.cat_views,
                                      again_out.data(), 1);
            if (!same(again_out, *ref)) {
                fail("lignum's .bin of the model predicts differently");
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, ".bin error: %s\n", e.what());
            fail("lignum's .bin of the model could not be saved or loaded");
        }
    }
    return 0;
}
