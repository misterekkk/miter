#include "model/json_io.hpp"

#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "model/lignum_export.hpp"
#include "model/oblivious.hpp"

namespace miter {

namespace {

/// Format 2 adds vector trees (`leaf_values`, shared multiclass rounds stored once). Format 3 adds
/// oblivious trees (`depth`, `levels`, `leaf_values`: Tree::oblivious). A model without them is
/// still written as format 1 or 2, byte for byte as before.
constexpr int kJsonFormatVersionOblivious = 3;
constexpr int kJsonFormatVersion = 2;
constexpr int kJsonFormatVersionScalar = 1;
constexpr std::size_t kMaxJsonDepth = 128U;
constexpr std::int64_t kMaxClasses = 4096;
constexpr std::size_t kMaxCategories = 253U;
constexpr std::size_t kMaxQuantizerKnots = 257U;

void append_utf8(std::string& out, unsigned int cp) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        throw std::runtime_error("Invalid Unicode code point in JSON string");
    }
}

void write_finite_double(std::ostringstream& os, double v, const char* field_name) {
    if (!std::isfinite(v)) {
        throw std::runtime_error(std::string("Cannot serialize non-finite JSON number for ") +
                                 field_name);
    }
    os << v;
}

void write_escaped_string(std::ostringstream& os, std::string_view sv) {
    os << '"';
    for (const unsigned char ch : sv) {
        switch (ch) {
        case '"':
            os << "\\\"";
            break;
        case '\\':
            os << "\\\\";
            break;
        case '\b':
            os << "\\b";
            break;
        case '\f':
            os << "\\f";
            break;
        case '\n':
            os << "\\n";
            break;
        case '\r':
            os << "\\r";
            break;
        case '\t':
            os << "\\t";
            break;
        default:
            if (ch < 0x20U) {
                os << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                   << static_cast<unsigned int>(ch) << std::dec;
            } else {
                os << static_cast<char>(ch);
            }
            break;
        }
    }
    os << '"';
}

struct JsonNumber {
    double d = 0.0;
    std::uint64_t u = 0U;
    bool exact_u64 = false;
};

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, JsonNumber, std::string, JsonArray, JsonObject> data;

    bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    bool is_number() const noexcept { return std::holds_alternative<JsonNumber>(data); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
    bool is_array() const noexcept { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const noexcept { return std::holds_alternative<JsonObject>(data); }

    bool as_bool() const {
        if (!is_bool()) {
            throw std::runtime_error("Expected JSON boolean");
        }
        return std::get<bool>(data);
    }

    double as_double() const {
        if (!is_number()) {
            throw std::runtime_error("Expected JSON number");
        }
        return std::get<JsonNumber>(data).d;
    }

    std::int64_t as_i64() const {
        if (!is_number()) {
            throw std::runtime_error("Expected JSON integer");
        }
        const JsonNumber& num = std::get<JsonNumber>(data);
        if (num.exact_u64 &&
            num.u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return static_cast<std::int64_t>(num.u);
        }
        const double v = num.d;
        // [-2^63, 2^63): the doubles a static_cast to int64 is defined for.
        if (!std::isfinite(v) || std::floor(v) != v || v < -9223372036854775808.0 ||
            v >= 9223372036854775808.0) {
            throw std::runtime_error("Expected JSON integer");
        }
        return static_cast<std::int64_t>(v);
    }

    std::uint64_t as_u64() const {
        if (!is_number()) {
            throw std::runtime_error("Expected JSON non-negative integer");
        }
        const JsonNumber& num = std::get<JsonNumber>(data);
        if (num.exact_u64) {
            return num.u;
        }
        const double v = num.d;
        if (!std::isfinite(v) || std::floor(v) != v || v < 0.0 || v >= 18446744073709551616.0) {
            throw std::runtime_error("Expected JSON non-negative integer");
        }
        return static_cast<std::uint64_t>(v);
    }

    const std::string& as_string() const {
        if (!is_string()) {
            throw std::runtime_error("Expected JSON string");
        }
        return std::get<std::string>(data);
    }

    const JsonArray& as_array() const {
        if (!is_array()) {
            throw std::runtime_error("Expected JSON array");
        }
        return std::get<JsonArray>(data);
    }

    const JsonObject& as_object() const {
        if (!is_object()) {
            throw std::runtime_error("Expected JSON object");
        }
        return std::get<JsonObject>(data);
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != input_.size()) {
            throw std::runtime_error("Unexpected trailing characters in JSON");
        }
        return v;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < input_.size() && (input_[pos_] == ' ' || input_[pos_] == '\t' ||
                                        input_[pos_] == '\n' || input_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= input_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }
        return input_[pos_];
    }

    char get() {
        const char ch = peek();
        ++pos_;
        return ch;
    }

    JsonValue parse_value() {
        skip_ws();
        const char ch = peek();
        if (ch == '{') {
            return parse_object();
        }
        if (ch == '[') {
            return parse_array();
        }
        if (ch == '"') {
            return JsonValue{parse_string()};
        }
        if (ch == 't') {
            expect_literal("true");
            return JsonValue{true};
        }
        if (ch == 'f') {
            expect_literal("false");
            return JsonValue{false};
        }
        if (ch == 'n') {
            expect_literal("null");
            return JsonValue{nullptr};
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch)) != 0) {
            return JsonValue{parse_number()};
        }
        throw std::runtime_error("Invalid JSON token");
    }

    void expect_literal(std::string_view lit) {
        if (input_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("Invalid JSON literal");
        }
        pos_ += lit.size();
    }

    std::string parse_string() {
        if (get() != '"') {
            throw std::runtime_error("Expected '\"'");
        }
        std::string out;
        while (pos_ < input_.size()) {
            const char ch = get();
            if (ch == '"') {
                return out;
            }
            if (ch == '\\') {
                const char esc = get();
                switch (esc) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    auto parse_hex4 = [this]() -> unsigned int {
                        if (pos_ + 4U > input_.size()) {
                            throw std::runtime_error("Invalid \\u escape");
                        }
                        unsigned int val = 0U;
                        for (int k = 0; k < 4; ++k) {
                            const char h = get();
                            val <<= 4U;
                            if (h >= '0' && h <= '9') {
                                val |= static_cast<unsigned int>(h - '0');
                            } else if (h >= 'a' && h <= 'f') {
                                val |= static_cast<unsigned int>(10 + (h - 'a'));
                            } else if (h >= 'A' && h <= 'F') {
                                val |= static_cast<unsigned int>(10 + (h - 'A'));
                            } else {
                                throw std::runtime_error("Invalid hex digit in \\u escape");
                            }
                        }
                        return val;
                    };
                    unsigned int cp = parse_hex4();
                    if (cp >= 0xD800U && cp <= 0xDBFFU) {
                        if (pos_ + 2U > input_.size() || input_[pos_] != '\\' ||
                            input_[pos_ + 1U] != 'u') {
                            throw std::runtime_error("Unpaired UTF-16 high surrogate in JSON");
                        }
                        pos_ += 2U;
                        const unsigned int low = parse_hex4();
                        if (low < 0xDC00U || low > 0xDFFFU) {
                            throw std::runtime_error("Invalid UTF-16 low surrogate in JSON");
                        }
                        cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                    } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                        throw std::runtime_error("Unpaired UTF-16 low surrogate in JSON");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    throw std::runtime_error("Invalid JSON escape sequence");
                }
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonNumber parse_number() {
        const std::size_t start = pos_;
        bool is_neg = false;
        bool has_frac_or_exp = false;
        if (input_[pos_] == '-') {
            is_neg = true;
            ++pos_;
        }
        if (pos_ >= input_.size() || std::isdigit(static_cast<unsigned char>(input_[pos_])) == 0) {
            throw std::runtime_error("Invalid JSON number");
        }
        while (pos_ < input_.size() &&
               std::isdigit(static_cast<unsigned char>(input_[pos_])) != 0) {
            ++pos_;
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ >= input_.size() ||
                std::isdigit(static_cast<unsigned char>(input_[pos_])) == 0) {
                throw std::runtime_error("Invalid JSON fraction");
            }
            while (pos_ < input_.size() &&
                   std::isdigit(static_cast<unsigned char>(input_[pos_])) != 0) {
                ++pos_;
            }
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= input_.size() ||
                std::isdigit(static_cast<unsigned char>(input_[pos_])) == 0) {
                throw std::runtime_error("Invalid JSON exponent");
            }
            while (pos_ < input_.size() &&
                   std::isdigit(static_cast<unsigned char>(input_[pos_])) != 0) {
                ++pos_;
            }
        }

        const std::string_view token = input_.substr(start, pos_ - start);
        std::istringstream iss{std::string(token)};
        iss.imbue(std::locale::classic());
        double val = 0.0;
        iss >> val;
        if (iss.fail() || !iss.eof()) {
            // Some standard libraries (libc++) fail the stream on a subnormal value such as
            // 1e-310, which a quantizer of a tiny-magnitude column can hold. strtod parses it;
            // the whole token must be consumed, so a locale with another decimal point still
            // fails rather than misreading.
            const std::string text(token);
            char* end = nullptr;
            val = std::strtod(text.c_str(), &end);
            if (end != text.c_str() + text.size()) {
                throw std::runtime_error("Failed to parse finite JSON number");
            }
        }
        if (!std::isfinite(val)) {
            throw std::runtime_error("Failed to parse finite JSON number");
        }
        JsonNumber res;
        res.d = val;
        if (!is_neg && !has_frac_or_exp) {
            std::uint64_t uval = 0U;
            const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), uval);
            if (ec == std::errc{} && ptr == token.data() + token.size()) {
                res.u = uval;
                res.exact_u64 = true;
            }
        }
        return res;
    }

    struct DepthGuard {
        std::size_t& depth;
        explicit DepthGuard(std::size_t& d) : depth(d) {
            if (depth >= kMaxJsonDepth) {
                throw std::runtime_error("JSON nesting depth exceeds maximum allowed limit");
            }
            ++depth;
        }
        ~DepthGuard() { --depth; }
    };

    JsonValue parse_array() {
        const DepthGuard guard(depth_);
        get(); // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue{std::move(arr)};
        }
        for (;;) {
            arr.push_back(parse_value());
            skip_ws();
            const char ch = get();
            if (ch == ']') {
                break;
            }
            if (ch != ',') {
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        const DepthGuard guard(depth_);
        get(); // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue{std::move(obj)};
        }
        for (;;) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') {
                throw std::runtime_error("Expected ':' in JSON object");
            }
            obj.emplace(std::move(key), parse_value());
            skip_ws();
            const char ch = get();
            if (ch == '}') {
                break;
            }
            if (ch != ',') {
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
        }
        return JsonValue{std::move(obj)};
    }

    std::string_view input_;
    std::size_t pos_ = 0U;
    std::size_t depth_ = 0U;
};

const JsonValue& require_field(const JsonObject& obj, std::string_view key) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        throw std::runtime_error("Missing JSON field: " + std::string(key));
    }
    return it->second;
}

std::string_view objective_to_str(Objective obj) {
    if (obj == Objective::Regression) {
        return "regression";
    }
    if (obj == Objective::Binary) {
        return "binary";
    }
    return "multiclass";
}

Objective objective_from_str(std::string_view s) {
    if (s == "regression") {
        return Objective::Regression;
    }
    if (s == "binary") {
        return Objective::Binary;
    }
    if (s == "multiclass") {
        return Objective::Multiclass;
    }
    throw std::runtime_error("Unsupported objective in model JSON");
}

std::string_view node_kind_to_str(NodeKind k) {
    switch (k) {
    case NodeKind::Leaf:
        return "leaf";
    case NodeKind::Axis:
        return "axis";
    case NodeKind::Oblique:
        return "oblique";
    case NodeKind::Categorical:
        return "categorical";
    case NodeKind::Ctr:
        return "ctr";
    }
    return "leaf";
}

NodeKind node_kind_from_str(std::string_view s) {
    if (s == "leaf") {
        return NodeKind::Leaf;
    }
    if (s == "axis") {
        return NodeKind::Axis;
    }
    if (s == "oblique") {
        return NodeKind::Oblique;
    }
    if (s == "categorical") {
        return NodeKind::Categorical;
    }
    if (s == "ctr") {
        return NodeKind::Ctr;
    }
    throw std::runtime_error("Unsupported node kind in model JSON");
}

std::string u64_to_hex(std::uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(16U, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<std::size_t>(i)] = kHex[v & 0xFULL];
        v >>= 4U;
    }
    return s;
}

std::uint64_t u64_from_hex(std::string_view s) {
    if (s.empty() || s.size() > 16U) {
        throw std::runtime_error("Invalid hex uint64 in model JSON");
    }
    std::uint64_t v = 0;
    for (const char ch : s) {
        v <<= 4U;
        if (ch >= '0' && ch <= '9') {
            v |= static_cast<std::uint64_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            v |= static_cast<std::uint64_t>(10 + (ch - 'a'));
        } else if (ch >= 'A' && ch <= 'F') {
            v |= static_cast<std::uint64_t>(10 + (ch - 'A'));
        } else {
            throw std::runtime_error("Invalid hex digit in model JSON");
        }
    }
    return v;
}

void write_children(std::ostringstream& os, const Node& nd, bool with_children) {
    if (with_children) {
        os << ", \"left_child\": " << nd.left_child << ", \"right_child\": " << nd.right_child;
    }
}

/// Node `nd` of `tree` as a JSON object; the split of an oblivious level has no child links.
void write_node(std::ostringstream& os, const Tree& tree, const Node& nd, bool with_children) {
    os << "{\"kind\": ";
    write_escaped_string(os, node_kind_to_str(nd.kind));
    if (nd.kind == NodeKind::Leaf) {
        os << ", \"leaf_value\": ";
        write_finite_double(os, nd.leaf_value, "leaf_value");
    } else if (nd.kind == NodeKind::Axis) {
        write_children(os, nd, with_children);
        os << ", \"feature\": " << nd.feature << ", \"threshold_u16\": " << nd.threshold_u16
           << ", \"nan_go_left\": " << (nd.nan_go_left ? "true" : "false") << ", \"split_gain\": ";
        write_finite_double(os, nd.split_gain, "split_gain");
    } else if (nd.kind == NodeKind::Categorical) {
        const auto& bs = tree.cat_bitsets[nd.cat_bitset_offset];
        write_children(os, nd, with_children);
        os << ", \"feature\": " << nd.feature << ", \"left_categories\": [";
        bool first = true;
        for (unsigned int code = 0; code < 256U; ++code) {
            if (cat_bitset_test(bs, static_cast<std::uint8_t>(code))) {
                if (!first) {
                    os << ", ";
                }
                os << code;
                first = false;
            }
        }
        os << "]"
           << ", \"default_go_left\": " << (nd.nan_go_left ? "true" : "false")
           << ", \"split_gain\": ";
        write_finite_double(os, nd.split_gain, "split_gain");
    } else if (nd.kind == NodeKind::Oblique) {
        const std::uint8_t k = nd.oblique_k;
        const std::uint32_t* feats =
            (k <= 3U) ? nd.oblique_features
                      : tree.oblique_overflow[nd.overflow_offset].features.data();
        const std::int16_t* weights =
            (k <= 3U) ? nd.oblique_weights
                      : tree.oblique_overflow[nd.overflow_offset].weights.data();
        const std::int64_t thr =
            (k <= 3U) ? (nd.oblique_fine ? nd.oblique_threshold_i64
                                         : static_cast<std::int64_t>(nd.threshold_i32))
                      : tree.oblique_overflow[nd.overflow_offset].threshold_i64;
        write_children(os, nd, with_children);
        os << ", \"k\": " << static_cast<unsigned int>(k) << ", \"features\": [";
        for (std::uint8_t q = 0; q < k; ++q) {
            if (q > 0U) {
                os << ", ";
            }
            os << feats[q];
        }
        os << "], \"weights\": [";
        for (std::uint8_t q = 0; q < k; ++q) {
            if (q > 0U) {
                os << ", ";
            }
            os << weights[q];
        }
        os << "]";
        if (k <= 3U && nd.oblique_nan_fill) { // MITER_EXP_BRD=oblnan0 (absent: no fill)
            os << ", \"nan_fill\": [";
            for (std::uint8_t q = 0; q < k; ++q) {
                if (q > 0U) {
                    os << ", ";
                }
                os << nd.oblique_fill[q];
            }
            os << "]";
        }
        if (k <= 3U && nd.oblique_fine) { // MITER_EXP_BRD=oblfine (absent: Q16 codes)
            os << ", \"fine\": true";
        }
        os << ", \"threshold\": " << thr
           << ", \"nan_go_left\": " << (nd.nan_go_left ? "true" : "false") << ", \"split_gain\": ";
        write_finite_double(os, nd.split_gain, "split_gain");
    } else if (nd.kind == NodeKind::Ctr) {
        write_children(os, nd, with_children);
        os << ", \"ctr_id\": " << nd.feature << ", \"ctr_threshold\": ";
        write_finite_double(os, static_cast<double>(nd.ctr_threshold), "ctr_threshold");
        os << ", \"split_gain\": ";
        write_finite_double(os, nd.split_gain, "split_gain");
    }
    os << "}";
}

int json_format_version(const Model& model) {
    for (const Tree& tree : model.trees) {
        if (tree.oblivious) {
            return kJsonFormatVersionOblivious;
        }
    }
    return model.shared_rounds() ? kJsonFormatVersion : kJsonFormatVersionScalar;
}

std::string write_model_json(const Model& model, int format_version);

} // namespace

std::string model_to_json(const Model& model, int format_version) {
    if (format_version == 0) {
        return write_model_json(model, json_format_version(model));
    }
    if (format_version != kJsonFormatVersionScalar && format_version != kJsonFormatVersion &&
        format_version != kJsonFormatVersionOblivious) {
        throw std::invalid_argument(
            "format_version must be 1, 2 or 3 (or 0 for the newest needed)");
    }
    if (format_version == kJsonFormatVersionScalar && model.shared_rounds()) {
        throw std::invalid_argument(
            "format_version 1 cannot hold shared multiclass rounds (vector leaves): use 2 or 3");
    }
    if (format_version < kJsonFormatVersionOblivious) {
        for (const Tree& tree : model.trees) {
            if (tree.oblivious) { // formats 1 and 2 hold full trees only
                return write_model_json(expand_model_trees(model), format_version);
            }
        }
    }
    return write_model_json(model, format_version);
}

namespace {

std::string write_model_json(const Model& model, int format_version) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17);

    os << "{\n";
    os << "  \"format_version\": " << format_version << ",\n";
    os << "  \"miter_version\": ";
    write_escaped_string(os, model.miter_version);
    os << ",\n";
    os << "  \"objective\": ";
    write_escaped_string(os, objective_to_str(model.objective));
    os << ",\n";
    os << "  \"init_score\": ";
    write_finite_double(os, model.init_score, "init_score");
    os << ",\n";
    if (model.objective == Objective::Multiclass || model.n_classes > 1U) {
        os << "  \"n_classes\": " << model.n_classes << ",\n";
        os << "  \"init_scores\": [";
        for (std::size_t k = 0; k < model.init_scores.size(); ++k) {
            if (k > 0U) {
                os << ", ";
            }
            write_finite_double(os, model.init_scores[k], "init_scores");
        }
        os << "],\n";
    }
    os << "  \"learning_rate\": ";
    write_finite_double(os, model.learning_rate, "learning_rate");
    os << ",\n";
    os << "  \"n_features\": " << model.n_features << ",\n";
    os << "  \"best_iteration\": " << model.best_iteration << ",\n";

    // Doubles go through write_finite_double: JSON has no inf or nan, and a file holding one
    // could be written but never read back.
    const auto param_double = [&os](const char* name, double v) {
        os << ", \"" << name << "\": ";
        write_finite_double(os, v, name);
    };
    os << "  \"params\": {"
       << "\"n_estimators\": " << model.params.n_estimators;
    param_double("learning_rate", model.params.learning_rate);
    os << ", \"num_leaves\": " << model.params.num_leaves
       << ", \"max_depth\": " << model.params.max_depth
       << ", \"min_data_in_leaf\": " << model.params.min_data_in_leaf;
    param_double("min_sum_hessian_in_leaf", model.params.min_sum_hessian_in_leaf);
    param_double("lambda_l2", model.params.lambda_l2);
    param_double("min_gain_to_split", model.params.min_gain_to_split);
    os << ", \"max_bin\": " << model.params.max_bin
       << ", \"max_cat_to_onehot\": " << model.params.max_cat_to_onehot
       << ", \"min_data_per_group\": " << model.params.min_data_per_group
       << ", \"max_categories\": " << model.params.max_categories;
    param_double("cat_smooth", model.params.cat_smooth);
    param_double("cat_l2", model.params.cat_l2);
    os << ", \"max_cat_threshold\": " << model.params.max_cat_threshold
       << ", \"m_mult\": " << model.params.m_mult << ", \"k_proj\": " << model.params.k_proj
       << ", \"oblique_max_depth\": " << model.params.oblique_max_depth
       << ", \"early_stopping_rounds\": " << model.params.early_stopping_rounds;
    param_double("time_limit", model.params.time_limit);
    os << ", \"n_jobs\": " << model.params.n_jobs
       << ", \"random_state\": " << model.params.random_state;
    // Written only when set, so models trained with defaults keep byte-identical JSON.
    if (model.params.early_stopping_rate != 0.0 || model.params.early_stopping_offset != 0) {
        param_double("early_stopping_rate", model.params.early_stopping_rate);
        os << ", \"early_stopping_offset\": " << model.params.early_stopping_offset;
    }
    if (model.params.feature_fraction != 1.0) {
        param_double("feature_fraction", model.params.feature_fraction);
    }
    if (model.params.bagging_fraction != 1.0) {
        param_double("bagging_fraction", model.params.bagging_fraction);
    }
    if (model.params.extra_trees) {
        os << ", \"extra_trees\": 1";
    }
    if (model.params.efb) {
        os << ", \"efb\": 1";
    }
    if (model.params.oblique_sample_rows != 0) {
        os << ", \"oblique_sample_rows\": " << model.params.oblique_sample_rows;
    }
    if (model.params.grow_policy != GrowPolicy::Leafwise) {
        os << ", \"grow_policy\": \"symmetric\"";
    }
    // Always written: the defaults changed in 0.2 (E9), and a file without them is read with the
    // old defaults below.
    os << ", \"max_ctr_complexity\": " << model.params.max_ctr_complexity
       << ", \"ctr_n_permutations\": " << model.params.ctr_n_permutations
       << ", \"ctr_min_cardinality\": " << model.params.ctr_min_cardinality;
    if (model.params.max_ctr_complexity != 0) {
        param_double("ctr_prior_weight", model.params.ctr_prior_weight);
        os << ", \"ctr_max_borders\": " << model.params.ctr_max_borders;
    }
    // Always written: absent means the behaviour before E18 (no bound, no row gate).
    os << ", \"ctr_max_combo_partners\": " << model.params.ctr_max_combo_partners
       << ", \"ctr_combo_min_rows\": " << model.params.ctr_combo_min_rows;
    if (model.params.ctr_model_size_reg != 0.5) {
        param_double("ctr_model_size_reg", model.params.ctr_model_size_reg);
    }
    if (model.params.quantizer_mode == QuantizerMode::Quantile) {
        os << ", \"quantizer_mode\": \"quantile\"";
    } else if (model.params.quantizer_mode == QuantizerMode::Auto) {
        os << ", \"quantizer_mode\": \"auto\"";
    } else if (model.params.quantizer_mode == QuantizerMode::AutoDataset) {
        os << ", \"quantizer_mode\": \"auto_dataset\"";
    }
    // Written only when not the default "auto": it changes training, never prediction.
    if (model.params.multiclass_trees == MulticlassTrees::PerClass) {
        os << ", \"multiclass_trees\": \"per_class\"";
    } else if (model.params.multiclass_trees == MulticlassTrees::Shared) {
        os << ", \"multiclass_trees\": \"shared\"";
    }
    // Written only when on (the value this fit resolved; "auto" never reaches the file): it
    // changes training, never prediction, and models trained without it keep byte-identical JSON.
    if (model.params.honest_min_depth >= 0) {
        os << ", \"honest_min_depth\": " << model.params.honest_min_depth;
    }
    os << "},\n";

    os << "  \"feature_names\": [";
    for (std::size_t i = 0; i < model.feature_names.size(); ++i) {
        if (i > 0U) {
            os << ", ";
        }
        write_escaped_string(os, model.feature_names[i]);
    }
    os << "],\n";

    // Written only when set (labels other than 0..K-1), so other models keep byte-identical JSON.
    if (!model.class_labels.empty()) {
        os << "  \"class_labels\": {\"type\": ";
        write_escaped_string(os, model.class_label_type);
        os << ", \"values\": [";
        for (std::size_t i = 0; i < model.class_labels.size(); ++i) {
            if (i > 0U) {
                os << ", ";
            }
            write_escaped_string(os, model.class_labels[i]);
        }
        os << "]},\n";
    }
    // Also written only when set: estimator settings the params above cannot give back.
    if (!model.estimator_params.empty()) {
        os << "  \"estimator_params\": ";
        write_escaped_string(os, model.estimator_params);
        os << ",\n";
    }
    // MITER_EXP_L10: the Python estimator's kernel blend, only when a fit accepted one.
    if (!model.kernel_prior.empty()) {
        os << "  \"kernel_prior\": ";
        write_escaped_string(os, model.kernel_prior);
        os << ",\n";
    }

    os << "  \"feature_kinds\": [";
    for (std::size_t i = 0; i < model.feature_kinds.size(); ++i) {
        if (i > 0U) {
            os << ", ";
        }
        os << static_cast<unsigned int>(model.feature_kinds[i]);
    }
    os << "],\n";

    os << "  \"quantizers\": [";
    for (std::size_t i = 0; i < model.quantizers.size(); ++i) {
        if (i > 0U) {
            os << ", ";
        }
        const auto& q = model.quantizers[i];
        os << "{\"lo\": ";
        write_finite_double(os, q.lo, "quantizer lo");
        os << ", \"scale\": ";
        write_finite_double(os, q.scale, "quantizer scale");
        os << ", \"is_constant\": " << (q.is_constant ? "true" : "false");
        if (!q.knots.empty()) {
            os << ", \"knots\": [";
            for (std::size_t ki = 0; ki < q.knots.size(); ++ki) {
                if (ki > 0U) {
                    os << ", ";
                }
                write_finite_double(os, q.knots[ki], "quantizer knots");
            }
            os << "]";
        }
        os << "}";
    }
    os << "],\n";

    // MITER_EXP_BRD=oblraw: written only when the fit stored them.
    if (!model.oblique_raw_moments.empty()) {
        os << "  \"oblique_raw_moments\": [";
        for (std::size_t i = 0; i < model.oblique_raw_moments.size(); ++i) {
            if (i > 0U) {
                os << ", ";
            }
            write_finite_double(os, model.oblique_raw_moments[i], "oblique_raw_moments");
        }
        os << "],\n";
    }
    // MITER_EXP_QB=dual: written only when the model has dual copies.
    if (!model.dual_source.empty()) {
        os << "  \"dual_source\": [";
        for (std::size_t i = 0; i < model.dual_source.size(); ++i) {
            if (i > 0U) {
                os << ", ";
            }
            os << model.dual_source[i];
        }
        os << "],\n";
    }

    os << "  \"cat_features\": [";
    for (std::size_t i = 0; i < model.cat_features.size(); ++i) {
        if (i > 0U) {
            os << ", ";
        }
        os << "[";
        const auto& cats = model.cat_features[i].categories;
        for (std::size_t c = 0; c < cats.size(); ++c) {
            if (c > 0U) {
                os << ", ";
            }
            write_escaped_string(os, cats[c]);
        }
        os << "]";
    }
    os << "],\n";

    if (!model.ctr_projections.empty()) {
        os << "  \"ctr_projections\": [";
        for (std::size_t i = 0; i < model.ctr_projections.size(); ++i) {
            if (i > 0U) {
                os << ", ";
            }
            const auto& proj = model.ctr_projections[i];
            os << "[";
            for (std::size_t k = 0; k < proj.cat_features.size(); ++k) {
                if (k > 0U) {
                    os << ", ";
                }
                os << proj.cat_features[k];
            }
            os << "]";
        }
        os << "],\n";
    }
    if (model.ctr_hash_scheme != 0U) {
        os << "  \"ctr_hash_scheme\": " << static_cast<unsigned int>(model.ctr_hash_scheme)
           << ",\n";
    }
    if (!model.ctr_tables.empty()) {
        os << "  \"ctr_tables\": [\n";
        for (std::size_t i = 0; i < model.ctr_tables.size(); ++i) {
            const auto& tb = model.ctr_tables[i];
            os << "    {\"projection\": " << tb.projection
               << ", \"kind\": " << static_cast<unsigned int>(tb.kind)
               << ", \"default_value\": " << static_cast<double>(tb.default_value)
               << ", \"mask\": \"" << u64_to_hex(tb.mask) << "\""
               << ", \"keys\": [";
            for (std::size_t j = 0; j < tb.keys.size(); ++j) {
                if (j > 0U) {
                    os << ", ";
                }
                os << "\"" << u64_to_hex(tb.keys[j]) << "\"";
            }
            os << "], \"slots\": [";
            for (std::size_t j = 0; j < tb.slots.size(); ++j) {
                if (j > 0U) {
                    os << ", ";
                }
                os << tb.slots[j];
            }
            os << "], \"values\": [";
            for (std::size_t j = 0; j < tb.values.size(); ++j) {
                if (j > 0U) {
                    os << ", ";
                }
                os << static_cast<double>(tb.values[j]);
            }
            os << "]}" << (i + 1U < model.ctr_tables.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
    }

    os << "  \"trees\": [\n";
    for (std::size_t t = 0; t < model.trees.size(); ++t) {
        const auto& tree = model.trees[t];
        if (tree.oblivious) {
            os << "    {\"depth\": " << tree.depth() << ", \"levels\": [\n";
            for (std::size_t d = 0; d < tree.nodes.size(); ++d) {
                os << "      ";
                write_node(os, tree, tree.nodes[d], false);
                os << (d + 1U < tree.nodes.size() ? "," : "") << "\n";
            }
            os << "    ], \"leaf_values\": [";
            for (std::size_t j = 0; j < tree.leaf_values.size(); ++j) {
                if (j > 0U) {
                    os << ", ";
                }
                write_finite_double(os, tree.leaf_values[j], "leaf_values");
            }
            os << "]}" << (t + 1U < model.trees.size() ? "," : "") << "\n";
            continue;
        }
        os << "    {\"n_leaves\": " << tree.n_leaves << ", \"nodes\": [\n";
        for (std::size_t n_idx = 0; n_idx < tree.nodes.size(); ++n_idx) {
            os << "      ";
            write_node(os, tree, tree.nodes[n_idx], true);
            os << (n_idx + 1U < tree.nodes.size() ? "," : "") << "\n";
        }
        os << "    ]";
        if (tree.is_vector()) {
            os << ", \"leaf_values\": [";
            for (std::size_t j = 0; j < tree.leaf_values.size(); ++j) {
                if (j > 0U) {
                    os << ", ";
                }
                write_finite_double(os, tree.leaf_values[j], "leaf_values");
            }
            os << "]";
        }
        os << "}" << (t + 1U < model.trees.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

// A CTR hash table as training writes it (lookup_ctr_table probes until an empty slot): empty, or a
// power-of-two size with mask = size - 1, at least one empty slot and slot entries that index
// `values`; finite values. The same rules as lignum's build_model.
void validate_ctr_table(const CtrTable& t) {
    if (!std::isfinite(t.default_value)) {
        throw std::runtime_error("ctr_table default_value must be finite in JSON");
    }
    if (t.slots.empty()) {
        if (t.mask != 0U || !t.values.empty()) {
            throw std::runtime_error("Empty ctr_table must have no values and mask 0 in JSON");
        }
        return;
    }
    const std::size_t n = t.slots.size();
    if (n < 2U || (n & (n - 1U)) != 0U || t.mask != static_cast<std::uint64_t>(n - 1U)) {
        throw std::runtime_error("ctr_table size must be a power of 2 matching its mask in JSON");
    }
    bool has_empty = false;
    for (const std::uint32_t slot : t.slots) {
        if (slot == 0U) {
            has_empty = true;
        } else if (slot > t.values.size()) {
            throw std::runtime_error("ctr_table slot index out of range in JSON");
        }
    }
    if (!has_empty) {
        throw std::runtime_error("ctr_table must have an empty slot in JSON");
    }
    for (const float v : t.values) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("ctr_table values must be finite in JSON");
        }
    }
}

// A tree as training writes it: node 0 is the root, children come after their parent and every
// other node has exactly one parent (no cycles, no shared or unreachable nodes), and n_leaves is
// the number of leaves. Evaluation walks from the root until a leaf, so this bounds every walk.
void validate_tree_structure(const Tree& tree) {
    std::vector<std::uint8_t> parents(tree.nodes.size(), 0U);
    std::size_t leaves = 0;
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const Node& nd = tree.nodes[i];
        if (nd.kind == NodeKind::Leaf) {
            ++leaves;
            continue;
        }
        for (const std::uint32_t child : {nd.left_child, nd.right_child}) {
            if (child <= i || parents[child] != 0U) {
                throw std::runtime_error(
                    "Tree nodes must have one parent each, children after parents, in model JSON");
            }
            parents[child] = 1U;
        }
    }
    for (std::size_t i = 1; i < tree.nodes.size(); ++i) {
        if (parents[i] == 0U) {
            throw std::runtime_error("Tree has a node no split reaches in model JSON");
        }
    }
    if (leaves != tree.n_leaves) {
        throw std::runtime_error("Tree n_leaves does not match its leaves in model JSON");
    }
}

/// A vector tree: a multiclass model (K >= 2), K finite values per leaf, the leaves being the
/// last `n_leaves` nodes (leaf slot = node id - first leaf).
void validate_vector_tree(const Tree& tree, std::size_t K) {
    if (K < 2U || tree.leaf_values.size() != static_cast<std::size_t>(tree.n_leaves) * K) {
        throw std::runtime_error(
            "Tree leaf_values must hold n_classes values per leaf in model JSON");
    }
    const std::size_t first_leaf = tree.nodes.size() - tree.n_leaves;
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        if ((tree.nodes[i].kind == NodeKind::Leaf) != (i >= first_leaf)) {
            throw std::runtime_error(
                "A tree with leaf_values must have its leaves last in model JSON");
        }
    }
    for (const double v : tree.leaf_values) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("leaf_values must be finite in model JSON");
        }
    }
}

/// Node of a tree in model JSON (`n_nodes` nodes; a split of an oblivious tree's level has no
/// child links). Categorical and k > 3 oblique splits append their set / weights to `tree`.
Node parse_node(const JsonObject& no, Tree& tree, const Model& model, std::size_t n_nodes,
                bool with_children) {
    Node nd;
    nd.kind = node_kind_from_str(require_field(no, "kind").as_string());
    if (nd.kind == NodeKind::Leaf) {
        if (!with_children) {
            throw std::runtime_error("An oblivious tree level must be a split in model JSON");
        }
        nd.leaf_value = require_field(no, "leaf_value").as_double();
    } else if (nd.kind == NodeKind::Axis) {
        const std::int64_t lc = with_children ? require_field(no, "left_child").as_i64() : 0;
        const std::int64_t rc = with_children ? require_field(no, "right_child").as_i64() : 0;
        const std::int64_t feat = require_field(no, "feature").as_i64();
        const std::int64_t thr = require_field(no, "threshold_u16").as_i64();
        if (lc < 0 || rc < 0 || static_cast<std::size_t>(lc) >= n_nodes ||
            static_cast<std::size_t>(rc) >= n_nodes || feat < 0 ||
            static_cast<std::size_t>(feat) >= model.n_features || thr < 0 || thr > 65535) {
            throw std::runtime_error("Out-of-bounds node indices/threshold in model JSON");
        }
        if (model.feature_kinds[static_cast<std::size_t>(feat)] != 0U) {
            throw std::runtime_error("Axis split on a categorical feature in model JSON");
        }
        if (model.quantizers[static_cast<std::size_t>(feat)].is_constant && thr >= 1 &&
            thr <= 65534) {
            throw std::runtime_error("Invalid threshold_u16 on constant feature in model JSON");
        }
        nd.left_child = static_cast<std::uint32_t>(lc);
        nd.right_child = static_cast<std::uint32_t>(rc);
        nd.feature = static_cast<std::uint32_t>(feat);
        nd.threshold_u16 = static_cast<std::uint16_t>(thr);
        nd.nan_go_left = require_field(no, "nan_go_left").as_bool();
        nd.split_gain = require_field(no, "split_gain").as_double();
    } else if (nd.kind == NodeKind::Categorical) {
        const std::int64_t lc = with_children ? require_field(no, "left_child").as_i64() : 0;
        const std::int64_t rc = with_children ? require_field(no, "right_child").as_i64() : 0;
        const std::int64_t feat = require_field(no, "feature").as_i64();
        if (lc < 0 || rc < 0 || static_cast<std::size_t>(lc) >= n_nodes ||
            static_cast<std::size_t>(rc) >= n_nodes || feat < 0 ||
            static_cast<std::size_t>(feat) >= model.n_features ||
            model.feature_kinds[static_cast<std::size_t>(feat)] != 1U) {
            throw std::runtime_error("Invalid categorical node indices in model JSON");
        }
        nd.left_child = static_cast<std::uint32_t>(lc);
        nd.right_child = static_cast<std::uint32_t>(rc);
        nd.feature = static_cast<std::uint32_t>(feat);
        nd.nan_go_left = require_field(no, "default_go_left").as_bool();
        nd.split_gain = require_field(no, "split_gain").as_double();

        CatBitset bs;
        for (const auto& lv : require_field(no, "left_categories").as_array()) {
            const std::int64_t code = lv.as_i64();
            if (code < 0 || code > 255) {
                throw std::runtime_error("Categorical code out of range [0, 255] in JSON");
            }
            cat_bitset_set(bs, static_cast<std::uint8_t>(code));
        }
        nd.cat_bitset_offset = static_cast<std::uint32_t>(tree.cat_bitsets.size());
        tree.cat_bitsets.push_back(bs);
    } else if (nd.kind == NodeKind::Oblique) {
        const std::int64_t lc = with_children ? require_field(no, "left_child").as_i64() : 0;
        const std::int64_t rc = with_children ? require_field(no, "right_child").as_i64() : 0;
        const std::int64_t k_i64 = require_field(no, "k").as_i64();
        if (lc < 0 || rc < 0 || static_cast<std::size_t>(lc) >= n_nodes ||
            static_cast<std::size_t>(rc) >= n_nodes || k_i64 < 2 || k_i64 > 8) {
            throw std::runtime_error("Invalid oblique node indices or k in model JSON");
        }
        const auto k = static_cast<std::uint8_t>(k_i64);
        const auto& feats_arr = require_field(no, "features").as_array();
        const auto& weights_arr = require_field(no, "weights").as_array();
        if (feats_arr.size() != k || weights_arr.size() != k) {
            throw std::runtime_error("Oblique features/weights array length mismatch");
        }
        const std::int64_t thr = require_field(no, "threshold").as_i64();
        nd.left_child = static_cast<std::uint32_t>(lc);
        nd.right_child = static_cast<std::uint32_t>(rc);
        nd.oblique_k = k;
        nd.nan_go_left = require_field(no, "nan_go_left").as_bool();
        nd.split_gain = require_field(no, "split_gain").as_double();

        // MITER_EXP_BRD=oblfine: a projection on the 24-bit fine codes (models without it: Q16).
        const auto fine_it = no.find("fine");
        const bool fine = fine_it != no.end() && fine_it->second.as_bool();
        if (fine && k > 3U) {
            throw std::runtime_error("Oblique fine split with k > 3 in model JSON");
        }
        if (k <= 3U) {
            if (fine) {
                nd.oblique_fine = true;
                nd.oblique_threshold_i64 = thr;
            } else {
                if (thr < -2147483648LL || thr > 2147483647LL) {
                    throw std::runtime_error("Oblique int32 threshold out of range in JSON");
                }
                nd.threshold_i32 = static_cast<std::int32_t>(thr);
            }
            for (std::uint8_t q = 0; q < k; ++q) {
                const std::int64_t fi = feats_arr[q].as_i64();
                const std::int64_t wi = weights_arr[q].as_i64();
                if (fi < 0 || static_cast<std::size_t>(fi) >= model.n_features ||
                    model.feature_kinds[static_cast<std::size_t>(fi)] != 0U || wi < -16384 ||
                    wi > 16384) {
                    throw std::runtime_error("Invalid oblique feature/weight in model JSON");
                }
                nd.oblique_features[q] = static_cast<std::uint32_t>(fi);
                nd.oblique_weights[q] = static_cast<std::int16_t>(wi);
            }
            // MITER_EXP_BRD=oblnan0: the NaN inputs' fill codes (models without them: no fill).
            if (const auto fit = no.find("nan_fill"); fit != no.end()) {
                const auto& fill_arr = fit->second.as_array();
                if (fill_arr.size() != k) {
                    throw std::runtime_error("Oblique nan_fill array length mismatch");
                }
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::int64_t ci = fill_arr[q].as_i64();
                    if (ci < -32768 || ci > 32766) {
                        throw std::runtime_error("Invalid oblique nan_fill code in model JSON");
                    }
                    nd.oblique_fill[q] = static_cast<std::int16_t>(ci);
                }
                nd.oblique_nan_fill = true;
            }
        } else {
            ObliqueOverflow ov;
            ov.threshold_i64 = thr;
            ov.features.reserve(k);
            ov.weights.reserve(k);
            for (std::uint8_t q = 0; q < k; ++q) {
                const std::int64_t fi = feats_arr[q].as_i64();
                const std::int64_t wi = weights_arr[q].as_i64();
                if (fi < 0 || static_cast<std::size_t>(fi) >= model.n_features ||
                    model.feature_kinds[static_cast<std::size_t>(fi)] != 0U || wi < -16384 ||
                    wi > 16384) {
                    throw std::runtime_error("Invalid oblique feature/weight in model JSON");
                }
                ov.features.push_back(static_cast<std::uint32_t>(fi));
                ov.weights.push_back(static_cast<std::int16_t>(wi));
            }
            nd.overflow_offset = static_cast<std::uint32_t>(tree.oblique_overflow.size());
            tree.oblique_overflow.push_back(std::move(ov));
        }
    } else if (nd.kind == NodeKind::Ctr) {
        const std::int64_t lc = with_children ? require_field(no, "left_child").as_i64() : 0;
        const std::int64_t rc = with_children ? require_field(no, "right_child").as_i64() : 0;
        const std::int64_t cid = require_field(no, "ctr_id").as_i64();
        if (lc < 0 || rc < 0 || static_cast<std::size_t>(lc) >= n_nodes ||
            static_cast<std::size_t>(rc) >= n_nodes || cid < 0 ||
            static_cast<std::size_t>(cid) >= model.ctr_tables.size()) {
            throw std::runtime_error("Invalid ctr node indices in model JSON");
        }
        nd.left_child = static_cast<std::uint32_t>(lc);
        nd.right_child = static_cast<std::uint32_t>(rc);
        nd.feature = static_cast<std::uint32_t>(cid);
        nd.ctr_threshold = static_cast<float>(require_field(no, "ctr_threshold").as_double());
        if (!std::isfinite(nd.ctr_threshold)) {
            throw std::runtime_error("ctr_threshold must be a finite float in model JSON");
        }
        nd.split_gain = require_field(no, "split_gain").as_double();
    } else {
        throw std::runtime_error("Unsupported node kind in model JSON");
    }
    return nd;
}

/// An oblivious tree in model JSON: `depth` in [0, kMaxObliviousDepth], one split per level and
/// 2^depth leaves of 1 value (or n_classes values: a vector tree of a multiclass model), finite.
Tree parse_oblivious_tree(const JsonObject& to, const Model& model) {
    if (to.find("nodes") != to.end() || to.find("n_leaves") != to.end()) {
        throw std::runtime_error("A tree in model JSON has both levels and nodes / n_leaves");
    }
    const std::int64_t depth = require_field(to, "depth").as_i64();
    if (depth < 0 || depth > static_cast<std::int64_t>(kMaxObliviousDepth)) {
        throw std::runtime_error("Oblivious tree depth must be in [0, 8] in model JSON");
    }
    const auto& levels = require_field(to, "levels").as_array();
    if (levels.size() != static_cast<std::size_t>(depth)) {
        throw std::runtime_error("Oblivious tree must have one level per depth in model JSON");
    }
    Tree tree;
    tree.oblivious = true;
    tree.n_leaves = std::uint32_t{1} << static_cast<unsigned int>(depth);
    tree.nodes.reserve(levels.size());
    for (const auto& lv : levels) {
        const auto& lo = lv.as_object();
        if (lo.find("left_child") != lo.end() || lo.find("right_child") != lo.end()) {
            throw std::runtime_error("An oblivious tree level has no child links in model JSON");
        }
        tree.nodes.push_back(parse_node(lo, tree, model, 1U, false));
    }
    const auto& vals = require_field(to, "leaf_values").as_array();
    const std::size_t n_leaves = tree.n_leaves;
    const std::size_t K = model.n_outputs();
    if (vals.size() != n_leaves && (K < 2U || vals.size() != n_leaves * K)) {
        throw std::runtime_error(
            "Oblivious tree leaf_values must hold 1 or n_classes values per leaf in model JSON");
    }
    tree.leaf_values.reserve(vals.size());
    for (const auto& v : vals) {
        const double x = v.as_double();
        if (!std::isfinite(x)) {
            throw std::runtime_error("leaf_values must be finite in model JSON");
        }
        tree.leaf_values.push_back(x);
    }
    return tree;
}

} // namespace

Model model_from_json(std::string_view json_text) {
    JsonParser parser(json_text);
    const JsonValue root_val = parser.parse();
    const auto& root = root_val.as_object();

    const std::int64_t fmt = require_field(root, "format_version").as_i64();
    if (fmt != kJsonFormatVersionScalar && fmt != kJsonFormatVersion &&
        fmt != kJsonFormatVersionOblivious) {
        throw std::runtime_error("Unsupported miter model JSON format_version");
    }

    Model model;
    model.miter_version = require_field(root, "miter_version").as_string();
    model.objective = objective_from_str(require_field(root, "objective").as_string());
    model.init_score = require_field(root, "init_score").as_double();
    if (const auto nc_it = root.find("n_classes"); nc_it != root.end()) {
        const std::int64_t nc = nc_it->second.as_i64();
        if (nc < 1 || nc > kMaxClasses) {
            throw std::runtime_error("Invalid n_classes in model JSON");
        }
        model.n_classes = static_cast<std::uint32_t>(nc);
    }
    if (const auto is_it = root.find("init_scores"); is_it != root.end()) {
        for (const auto& sv : is_it->second.as_array()) {
            model.init_scores.push_back(sv.as_double());
        }
    }
    if (model.objective == Objective::Multiclass &&
        (model.n_classes < 2U || model.init_scores.size() != model.n_classes)) {
        throw std::runtime_error("Multiclass model JSON missing valid n_classes / init_scores");
    }
    model.learning_rate = require_field(root, "learning_rate").as_double();
    const std::int64_t n_feat_i64 = require_field(root, "n_features").as_i64();
    const std::int64_t best_iter_i64 = require_field(root, "best_iteration").as_i64();
    if (n_feat_i64 <= 0 || best_iter_i64 < 0) {
        throw std::runtime_error("Invalid n_features or best_iteration in model JSON");
    }
    model.n_features = static_cast<std::size_t>(n_feat_i64);
    model.best_iteration = static_cast<std::size_t>(best_iter_i64);

    // A file holds the honest_min_depth the fit used, and only when honest selection was on: a
    // missing value means it was off (whether set "off" or resolved from "auto"), not "auto".
    model.params.honest_min_depth = kHonestOff;
    if (const auto it = root.find("params"); it != root.end()) {
        const auto& p = it->second.as_object();
        model.params.n_estimators = static_cast<int>(require_field(p, "n_estimators").as_i64());
        model.params.learning_rate = require_field(p, "learning_rate").as_double();
        model.params.num_leaves = static_cast<int>(require_field(p, "num_leaves").as_i64());
        model.params.max_depth = static_cast<int>(require_field(p, "max_depth").as_i64());
        model.params.min_data_in_leaf =
            static_cast<int>(require_field(p, "min_data_in_leaf").as_i64());
        model.params.min_sum_hessian_in_leaf =
            require_field(p, "min_sum_hessian_in_leaf").as_double();
        model.params.lambda_l2 = require_field(p, "lambda_l2").as_double();
        model.params.min_gain_to_split = require_field(p, "min_gain_to_split").as_double();
        model.params.max_bin = static_cast<int>(require_field(p, "max_bin").as_i64());
        if (const auto mco = p.find("max_cat_to_onehot"); mco != p.end()) {
            model.params.max_cat_to_onehot = static_cast<int>(mco->second.as_i64());
        }
        if (const auto mdg = p.find("min_data_per_group"); mdg != p.end()) {
            model.params.min_data_per_group = static_cast<int>(mdg->second.as_i64());
        }
        if (const auto mc = p.find("max_categories"); mc != p.end()) {
            model.params.max_categories = static_cast<int>(mc->second.as_i64());
        }
        if (const auto cs = p.find("cat_smooth"); cs != p.end()) {
            model.params.cat_smooth = cs->second.as_double();
        }
        if (const auto cl = p.find("cat_l2"); cl != p.end()) {
            model.params.cat_l2 = cl->second.as_double();
        }
        if (const auto mct = p.find("max_cat_threshold"); mct != p.end()) {
            model.params.max_cat_threshold = static_cast<int>(mct->second.as_i64());
        }
        model.params.m_mult = static_cast<int>(require_field(p, "m_mult").as_i64());
        model.params.k_proj = static_cast<int>(require_field(p, "k_proj").as_i64());
        if (const auto omd = p.find("oblique_max_depth"); omd != p.end()) {
            model.params.oblique_max_depth = static_cast<int>(omd->second.as_i64());
        }
        model.params.early_stopping_rounds =
            static_cast<int>(require_field(p, "early_stopping_rounds").as_i64());
        if (const auto esr = p.find("early_stopping_rate"); esr != p.end()) {
            model.params.early_stopping_rate = esr->second.as_double();
        }
        if (const auto eso = p.find("early_stopping_offset"); eso != p.end()) {
            model.params.early_stopping_offset = static_cast<int>(eso->second.as_i64());
        }
        model.params.time_limit = require_field(p, "time_limit").as_double();
        model.params.n_jobs = static_cast<int>(require_field(p, "n_jobs").as_i64());
        model.params.random_state = require_field(p, "random_state").as_u64();
        if (const auto ff = p.find("feature_fraction"); ff != p.end()) {
            model.params.feature_fraction = ff->second.as_double();
        }
        if (const auto bf = p.find("bagging_fraction"); bf != p.end()) {
            model.params.bagging_fraction = bf->second.as_double();
        }
        if (const auto et = p.find("extra_trees"); et != p.end()) {
            model.params.extra_trees = (et->second.as_i64() != 0);
        }
        // oblique_min_distinct, oblique_binary_penalty, oblique_gain_margin (removed in 0.1.1)
        // were training-only and are ignored when present in older files.
        if (const auto efb = p.find("efb"); efb != p.end()) {
            model.params.efb = (efb->second.as_i64() != 0);
        }
        if (const auto osr = p.find("oblique_sample_rows"); osr != p.end()) {
            model.params.oblique_sample_rows = static_cast<int>(osr->second.as_i64());
        }
        if (const auto gp = p.find("grow_policy"); gp != p.end()) {
            const std::string& gpv = gp->second.as_string();
            if (gpv == "leafwise") {
                model.params.grow_policy = GrowPolicy::Leafwise;
            } else if (gpv == "symmetric") {
                model.params.grow_policy = GrowPolicy::Symmetric;
            } else {
                throw std::runtime_error("Unknown grow_policy in model JSON");
            }
        }
        // Files written before the 0.2 defaults omit these when CTR was off: the old defaults.
        model.params.max_ctr_complexity = 0;
        model.params.ctr_n_permutations = 1;
        model.params.ctr_min_cardinality = 0;
        if (const auto mcc = p.find("max_ctr_complexity"); mcc != p.end()) {
            model.params.max_ctr_complexity = static_cast<int>(mcc->second.as_i64());
        }
        if (const auto cpw = p.find("ctr_prior_weight"); cpw != p.end()) {
            model.params.ctr_prior_weight = cpw->second.as_double();
        }
        if (const auto cnp = p.find("ctr_n_permutations"); cnp != p.end()) {
            model.params.ctr_n_permutations = static_cast<int>(cnp->second.as_i64());
        }
        if (const auto cmb = p.find("ctr_max_borders"); cmb != p.end()) {
            model.params.ctr_max_borders = static_cast<int>(cmb->second.as_i64());
        }
        if (const auto cmc = p.find("ctr_min_cardinality"); cmc != p.end()) {
            model.params.ctr_min_cardinality = static_cast<int>(cmc->second.as_i64());
        }
        // Files written before E18 omit these: no bound and no row gate.
        model.params.ctr_max_combo_partners = 0;
        model.params.ctr_combo_min_rows = 0;
        if (const auto cmr = p.find("ctr_combo_min_rows"); cmr != p.end()) {
            const std::int64_t v = cmr->second.as_i64();
            if (v < 0 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("ctr_combo_min_rows must be a non-negative int");
            }
            model.params.ctr_combo_min_rows = static_cast<int>(v);
        }
        if (const auto cmp = p.find("ctr_max_combo_partners"); cmp != p.end()) {
            const std::int64_t v = cmp->second.as_i64();
            if (v < 0 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("ctr_max_combo_partners must be a non-negative int");
            }
            model.params.ctr_max_combo_partners = static_cast<int>(v);
        }
        if (const auto csr = p.find("ctr_model_size_reg"); csr != p.end()) {
            model.params.ctr_model_size_reg = csr->second.as_double();
        }
        if (const auto qm = p.find("quantizer_mode"); qm != p.end()) {
            const std::string& qmv = qm->second.as_string();
            if (qmv == "linear") {
                model.params.quantizer_mode = QuantizerMode::Linear;
            } else if (qmv == "quantile") {
                model.params.quantizer_mode = QuantizerMode::Quantile;
            } else if (qmv == "auto") {
                model.params.quantizer_mode = QuantizerMode::Auto;
            } else if (qmv == "auto_dataset") {
                model.params.quantizer_mode = QuantizerMode::AutoDataset;
            } else {
                throw std::runtime_error("Unknown quantizer_mode in model JSON");
            }
        }
        if (const auto mt = p.find("multiclass_trees"); mt != p.end()) {
            const std::string& mtv = mt->second.as_string();
            if (mtv == "auto") {
                model.params.multiclass_trees = MulticlassTrees::Auto;
            } else if (mtv == "per_class") {
                model.params.multiclass_trees = MulticlassTrees::PerClass;
            } else if (mtv == "shared") {
                model.params.multiclass_trees = MulticlassTrees::Shared;
            } else {
                throw std::runtime_error("Unknown multiclass_trees in model JSON");
            }
        }
        if (const auto hmd = p.find("honest_min_depth"); hmd != p.end()) {
            const std::int64_t v = hmd->second.as_i64();
            if (v < 0 || v > 8) {
                throw std::runtime_error("honest_min_depth in model JSON must be in [0, 8]");
            }
            model.params.honest_min_depth = static_cast<int>(v);
        }
    }

    for (const auto& fn : require_field(root, "feature_names").as_array()) {
        model.feature_names.push_back(fn.as_string());
    }
    for (const auto& fk : require_field(root, "feature_kinds").as_array()) {
        const std::int64_t kind_i = fk.as_i64();
        if (kind_i != 0 && kind_i != 1) {
            throw std::runtime_error("Invalid feature_kind in model JSON");
        }
        model.feature_kinds.push_back(static_cast<std::uint8_t>(kind_i));
    }
    for (const auto& qv : require_field(root, "quantizers").as_array()) {
        const auto& qo = qv.as_object();
        QuantizerInfo q;
        q.lo = require_field(qo, "lo").as_double();
        q.scale = require_field(qo, "scale").as_double();
        q.is_constant = require_field(qo, "is_constant").as_bool();
        if (const auto kn = qo.find("knots"); kn != qo.end()) {
            const auto& karr = kn->second.as_array();
            if (!karr.empty()) {
                if (karr.size() < 2U || karr.size() > kMaxQuantizerKnots) {
                    throw std::runtime_error(
                        "Quantizer knots must have size in [2, 257] in model JSON");
                }
                q.knots.reserve(karr.size());
                for (const auto& kv : karr) {
                    const double val = kv.as_double();
                    if (!std::isfinite(val)) {
                        throw std::runtime_error("Quantizer knot must be finite in model JSON");
                    }
                    if (!q.knots.empty() && val <= q.knots.back()) {
                        throw std::runtime_error(
                            "Quantizer knots must be strictly increasing in model JSON");
                    }
                    q.knots.push_back(val);
                }
            }
        }
        // Linear codes use lo and scale; quantile codes (knots) and constant columns do not.
        if (!std::isfinite(q.lo) || !std::isfinite(q.scale) ||
            (!q.is_constant && q.knots.empty() && !(q.scale > 0.0))) {
            throw std::runtime_error("Quantizer lo/scale must be finite (scale > 0) in model JSON");
        }
        model.quantizers.push_back(std::move(q));
    }

    if (const auto cf_it = root.find("cat_features"); cf_it != root.end()) {
        for (const auto& cf_arr : cf_it->second.as_array()) {
            const auto& cats_arr = cf_arr.as_array();
            if (cats_arr.size() > kMaxCategories) {
                throw std::runtime_error(
                    "Categorical feature exceeds 253 categories in model JSON");
            }
            CatFeatureInfo info;
            info.categories.reserve(cats_arr.size());
            for (const auto& cat_s : cats_arr) {
                info.categories.push_back(cat_s.as_string());
            }
            model.cat_features.push_back(std::move(info));
        }
    } else {
        for (const std::uint8_t fk : model.feature_kinds) {
            if (fk != 0U) {
                throw std::runtime_error("Missing cat_features for categorical model in JSON");
            }
        }
        model.cat_features.resize(model.n_features);
    }

    if (model.feature_names.size() != model.n_features ||
        model.feature_kinds.size() != model.n_features ||
        model.quantizers.size() != model.n_features ||
        model.cat_features.size() != model.n_features) {
        throw std::runtime_error("Feature metadata size mismatch in model JSON");
    }
    if (const auto om_it = root.find("oblique_raw_moments"); om_it != root.end()) {
        const auto& om = om_it->second.as_array();
        if (om.size() % 3U != 0U) {
            throw std::runtime_error("Invalid oblique_raw_moments size in model JSON");
        }
        for (const auto& v : om) {
            model.oblique_raw_moments.push_back(v.as_double());
        }
    }
    if (const auto ds_it = root.find("dual_source"); ds_it != root.end()) {
        const auto& arr = ds_it->second.as_array();
        if (arr.empty() || arr.size() >= model.n_features) {
            throw std::runtime_error("Invalid dual_source size in model JSON");
        }
        const std::size_t n_in = model.n_features - arr.size();
        for (std::size_t c = 0; c < arr.size(); ++c) {
            const std::int64_t src = arr[c].as_i64();
            if (src < 0 || static_cast<std::size_t>(src) >= n_in ||
                model.feature_kinds[static_cast<std::size_t>(src)] != 0U ||
                model.feature_kinds[n_in + c] != 0U) {
                throw std::runtime_error("Invalid dual_source entry in model JSON");
            }
            model.dual_source.push_back(static_cast<std::uint32_t>(src));
        }
    }

    if (const auto cl_it = root.find("class_labels"); cl_it != root.end()) {
        const auto& clo = cl_it->second.as_object();
        model.class_label_type = require_field(clo, "type").as_string();
        for (const auto& lv : require_field(clo, "values").as_array()) {
            model.class_labels.push_back(lv.as_string());
        }
        const std::size_t k_labels = (model.objective == Objective::Multiclass)
                                         ? static_cast<std::size_t>(model.n_classes)
                                         : std::size_t{2};
        if (model.objective == Objective::Regression || model.class_labels.size() != k_labels ||
            model.class_label_type.empty()) {
            throw std::runtime_error(
                "class_labels in model JSON must hold one label per class and a type");
        }
    }
    if (const auto ep_it = root.find("estimator_params"); ep_it != root.end()) {
        model.estimator_params = ep_it->second.as_string();
    }
    if (const auto kp_it = root.find("kernel_prior"); kp_it != root.end()) {
        model.kernel_prior = kp_it->second.as_string();
    }

    if (const auto cp_it = root.find("ctr_projections"); cp_it != root.end()) {
        for (const auto& pv : cp_it->second.as_array()) {
            CtrProjection proj;
            for (const auto& fv : pv.as_array()) {
                const std::int64_t fi = fv.as_i64();
                if (fi < 0 || static_cast<std::size_t>(fi) >= model.n_features ||
                    model.feature_kinds[static_cast<std::size_t>(fi)] != 1U) {
                    throw std::runtime_error("Invalid ctr_projection feature index in JSON");
                }
                proj.cat_features.push_back(static_cast<std::uint32_t>(fi));
            }
            if (proj.cat_features.empty() || proj.cat_features.size() > 3U) {
                throw std::runtime_error("ctr_projection must combine 1 to 3 features in JSON");
            }
            model.ctr_projections.push_back(std::move(proj));
        }
    }
    // fix-ctr1: absent in models saved before (their keys chain from h0: scheme 0).
    if (const auto hs_it = root.find("ctr_hash_scheme"); hs_it != root.end()) {
        const std::int64_t hs = hs_it->second.as_i64();
        if (hs != 0 && hs != 1) {
            throw std::runtime_error("Invalid ctr_hash_scheme in model JSON (0 or 1)");
        }
        model.ctr_hash_scheme = static_cast<std::uint8_t>(hs);
    }
    if (const auto ct_it = root.find("ctr_tables"); ct_it != root.end()) {
        for (const auto& tv : ct_it->second.as_array()) {
            const auto& to = tv.as_object();
            CtrTable tbl;
            const std::int64_t pi = require_field(to, "projection").as_i64();
            if (pi < 0 || static_cast<std::size_t>(pi) >= model.ctr_projections.size()) {
                throw std::runtime_error("Invalid ctr_table projection index in JSON");
            }
            tbl.projection = static_cast<std::uint32_t>(pi);
            const std::int64_t kd = require_field(to, "kind").as_i64();
            if (kd != 0 && kd != 1) {
                throw std::runtime_error("Invalid ctr_table kind in JSON");
            }
            tbl.kind = (kd == 0) ? CtrKind::TargetMean : CtrKind::Counter;
            tbl.default_value = static_cast<float>(require_field(to, "default_value").as_double());
            tbl.mask = u64_from_hex(require_field(to, "mask").as_string());
            for (const auto& kv : require_field(to, "keys").as_array()) {
                tbl.keys.push_back(u64_from_hex(kv.as_string()));
            }
            for (const auto& sv : require_field(to, "slots").as_array()) {
                const std::int64_t slot = sv.as_i64();
                if (slot < 0 || slot > 0xFFFFFFFFLL) {
                    throw std::runtime_error("ctr_table slot out of range in JSON");
                }
                tbl.slots.push_back(static_cast<std::uint32_t>(slot));
            }
            for (const auto& vv : require_field(to, "values").as_array()) {
                tbl.values.push_back(static_cast<float>(vv.as_double()));
            }
            if (tbl.keys.size() != tbl.slots.size()) {
                throw std::runtime_error("ctr_table keys/slots size mismatch in JSON");
            }
            validate_ctr_table(tbl);
            model.ctr_tables.push_back(std::move(tbl));
        }
    }

    for (const auto& tv : require_field(root, "trees").as_array()) {
        const auto& to = tv.as_object();
        if (to.find("levels") != to.end()) {
            if (fmt < kJsonFormatVersionOblivious) {
                throw std::runtime_error("Oblivious trees need model JSON format_version 3");
            }
            Tree tree = parse_oblivious_tree(to, model);
            if (!model.trees.empty() && tree.is_vector() != model.trees.front().is_vector()) {
                throw std::runtime_error("Model JSON mixes vector and single-output trees");
            }
            model.trees.push_back(std::move(tree));
            continue;
        }
        Tree tree;
        const std::int64_t nl_i64 = require_field(to, "n_leaves").as_i64();
        if (nl_i64 < 1 || nl_i64 > 0xFFFFFFFFLL) {
            throw std::runtime_error("Invalid tree n_leaves in model JSON");
        }
        tree.n_leaves = static_cast<std::uint32_t>(nl_i64);
        const auto& nodes_arr = require_field(to, "nodes").as_array();
        if (nodes_arr.empty()) {
            throw std::runtime_error("Empty tree nodes array in model JSON");
        }
        tree.nodes.reserve(nodes_arr.size());
        for (const auto& nv : nodes_arr) {
            tree.nodes.push_back(parse_node(nv.as_object(), tree, model, nodes_arr.size(), true));
        }
        validate_tree_structure(tree);
        if (const auto lv = to.find("leaf_values"); lv != to.end()) {
            if (fmt < kJsonFormatVersion) {
                throw std::runtime_error("leaf_values need model JSON format_version 2");
            }
            for (const auto& v : lv->second.as_array()) {
                tree.leaf_values.push_back(v.as_double());
            }
            validate_vector_tree(tree, model.n_outputs());
        }
        if (!model.trees.empty() && tree.is_vector() != model.trees.front().is_vector()) {
            throw std::runtime_error("Model JSON mixes vector and single-output trees");
        }
        model.trees.push_back(std::move(tree));
    }
    // A shared fit saved as format 1 (K copies of each round's structure) is stored once, only
    // when shared training was actually possible. Older E24a files without `multiclass_trees`
    // default to Auto and still compact for symmetric K in [4, 64] when gains and splits match.
    if (fmt == 1 && model.objective == Objective::Multiclass &&
        model.params.grow_policy == GrowPolicy::Symmetric && model.params.bagging_fraction >= 1.0 &&
        model.n_classes >= 2U && model.n_classes <= 64U &&
        (model.params.multiclass_trees == MulticlassTrees::Shared ||
         (model.params.multiclass_trees == MulticlassTrees::Auto && model.n_classes >= 4U))) {
        compact_shared_rounds(model);
    }
    // Symmetric trees load in the oblivious form (older files are converted); with the opt-out
    // MITER_EXP_COMPACT_TREES=0 every tree loads in the full form, so the model saves as format 1
    // or 2 again.
    if (compact_trees_enabled()) {
        compact_model_trees(model);
    } else {
        for (Tree& tree : model.trees) {
            if (tree.oblivious) {
                tree = expand_oblivious(tree);
            }
        }
    }
    if (model.best_iteration > model.n_rounds()) {
        throw std::runtime_error("best_iteration exceeds number of rounds in model JSON");
    }
    return model;
}

namespace {

// A temporary file name next to `target` that no other save picks: the address of a local was
// the same in two processes (or two saves of one thread), which could then write the same temp
// file before the rename. Random bits from the OS, the clock and a process-wide counter differ
// between processes and between calls.
std::filesystem::path unique_temp_path(const std::filesystem::path& target) {
    static std::atomic<std::uint64_t> counter{0U};
    std::random_device rd;
    const std::uint64_t random_bits = (static_cast<std::uint64_t>(rd()) << 32U) ^ rd();
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::ostringstream name;
    name << target.filename().string() << ".tmp." << std::hex << random_bits << '.' << ticks << '.'
         << counter.fetch_add(1U, std::memory_order_relaxed);
    return target.parent_path() / name.str();
}

} // namespace

void save_model_json(const Model& model, const std::string& path, int format_version) {
    const std::string content = model_to_json(model, format_version);
    const std::filesystem::path target(path);
    const std::filesystem::path tmp = unique_temp_path(target);
    try {
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                throw std::runtime_error("Failed to open model file for writing: " + path);
            }
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.flush();
            if (!ofs) {
                throw std::runtime_error("Failed to write model file: " + path);
            }
        }
        std::filesystem::rename(tmp, target);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw;
    }
}

Model load_model_json(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open model file for reading: " + path);
    }
    const auto size = ifs.tellg();
    if (size < 0) {
        throw std::runtime_error("Failed to determine model file size: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::string content(static_cast<std::size_t>(size), '\0');
    if (size > 0 && !ifs.read(content.data(), size)) {
        throw std::runtime_error("Failed to read model file: " + path);
    }
    return model_from_json(content);
}

} // namespace miter
