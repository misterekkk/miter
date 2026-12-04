#include <gtest/gtest.h>
#include <stdexcept>

#include "core/exp_gate.hpp"

namespace {

using miter::Objective;
using miter::parse_exp_gate;

TEST(ExpGate, UnsetAdmitsEveryFit) {
    for (const char* raw : {static_cast<const char*>(nullptr), ""}) {
        const auto g = parse_exp_gate(raw);
        EXPECT_FALSE(g.on);
        EXPECT_TRUE(g.admits(Objective::Binary, 1000000U));
        EXPECT_TRUE(g.admits(Objective::Multiclass, 10U));
        EXPECT_TRUE(g.admits(Objective::Regression, 10U));
    }
}

TEST(ExpGate, KindsAndRows) {
    const auto b = parse_exp_gate("bin:1000");
    EXPECT_TRUE(b.admits(Objective::Binary, 1000U));
    EXPECT_FALSE(b.admits(Objective::Binary, 1001U));
    EXPECT_FALSE(b.admits(Objective::Multiclass, 100U));
    EXPECT_FALSE(b.admits(Objective::Regression, 100U));
    const auto c = parse_exp_gate("clf:500");
    EXPECT_TRUE(c.admits(Objective::Binary, 500U));
    EXPECT_TRUE(c.admits(Objective::Multiclass, 500U));
    EXPECT_FALSE(c.admits(Objective::Multiclass, 501U));
    EXPECT_FALSE(c.admits(Objective::Regression, 100U));
    const auto m = parse_exp_gate("mc:1000");
    EXPECT_FALSE(m.admits(Objective::Binary, 100U));
    EXPECT_TRUE(m.admits(Objective::Multiclass, 1000U));
    EXPECT_FALSE(m.admits(Objective::Multiclass, 1001U));
    EXPECT_FALSE(m.admits(Objective::Regression, 100U));
    const auto a = parse_exp_gate("all:0");
    EXPECT_FALSE(a.admits(Objective::Regression, 1U));
    EXPECT_TRUE(parse_exp_gate("all:20").admits(Objective::Regression, 20U));
}

TEST(ExpGate, RejectsMalformed) {
    for (const char* raw : {"bin", "bin:", "reg:100", "bin:-1", "bin:1e3", ":100"}) {
        EXPECT_THROW(parse_exp_gate(raw), std::invalid_argument) << raw;
    }
}

} // namespace
