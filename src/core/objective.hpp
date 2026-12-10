#pragma once

#include <miter/model.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace miter {

double sigmoid(double z) noexcept;

void validate_targets_and_weights(Objective obj, std::span<const double> y,
                                  std::span<const double> sample_weight);

std::uint32_t infer_and_validate_multiclass_targets(std::span<const double> y,
                                                    std::span<const double> sample_weight,
                                                    std::uint32_t expected_classes = 0U);

double compute_init_score(Objective obj, std::span<const double> y,
                          std::span<const double> sample_weight, int n_jobs = 1);

std::vector<double> compute_multiclass_init_scores(std::span<const double> y,
                                                   std::span<const double> sample_weight,
                                                   std::uint32_t n_classes, int n_jobs = 1);

void compute_gradients(Objective obj, std::span<const double> scores, std::span<const double> y,
                       std::span<const double> sample_weight, float* g, float* h,
                       int n_jobs = 1) noexcept;

void compute_multiclass_gradients(const double* scores_class_major, std::size_t n,
                                  std::uint32_t n_classes, std::span<const double> y,
                                  std::span<const double> sample_weight, float* g_class_major,
                                  float* h_class_major, int n_jobs = 1);

double compute_loss(Objective obj, std::span<const double> scores, std::span<const double> y,
                    std::span<const double> sample_weight, int n_jobs = 1) noexcept;

// MITER_EXP_HUBER (research switch, off by default): a robust loss for regression's gradients.
//   hub  : Huber, psi(r) = clip(r, -delta, delta);
//   phub : pseudo-Huber, psi(r) = r / sqrt(1 + (r / delta)^2);
// with delta_t = 1.345 sigma_t each round, sigma_t = 1.4826 MAD of the current training residuals
// (95 % efficiency under normal noise). The hessian is the IRLS weight psi(r) / r (1 inside,
// delta / |r| for Huber outside), not the Newton second derivative: Huber's is 0 outside, so a
// leaf of outliers would take -G / lambda, and pseudo-Huber's (1 + (r/delta)^2)^-1.5 overshoots
// the same way. With psi(r) / r every row's g / h is its raw residual and h its robustness
// weight: the tree sees weighted least squares, leaf -G / H a weighted mean of the residuals.
// The validation loss, the stop and the init score (the mean) stay squared error.
enum class RobustReg : std::uint8_t { Off = 0, Huber = 1, PseudoHuber = 2 };

// Reads MITER_EXP_HUBER: unset / "" / "0" = Off, "hub", "phub"; throws std::invalid_argument
// otherwise.
RobustReg robust_reg_from_env();

// The robust scale of the residuals r_i = y_i - scores_i: 1.4826 MAD; when the MAD is 0 (over half
// the residuals tie at the median) sqrt(pi / 2) x the mean absolute deviation from the median
// (also consistent for normal noise); 0 if every residual is equal. Unweighted. buf: scratch.
double robust_residual_scale(std::span<const double> scores, std::span<const double> y,
                             std::vector<double>& buf);

// Replaces squared-error g, h (as compute_gradients wrote them) with the robust loss's g = w psi(r)
// and h = w psi(r) / r, delta = 1.345 robust_residual_scale. Returns delta (0: g, h unchanged).
double apply_robust_regression(RobustReg mode, std::span<const double> scores,
                               std::span<const double> y, std::span<const double> sample_weight,
                               float* g, float* h, std::vector<double>& buf);

double compute_multiclass_loss(const double* scores_class_major, std::size_t n,
                               std::uint32_t n_classes, std::span<const double> y,
                               std::span<const double> sample_weight, int n_jobs = 1);

} // namespace miter
