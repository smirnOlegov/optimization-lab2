#pragma once

#include "../../optimizer.h"
#include "../../utils/linalg.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace optlab {

// Accelerated GRAAL ("Nesterov Finds GRAAL", arXiv:2507.09823) — ported from
// lab1. Adaptive step using a curvature estimator computed via Bregman
// divergence. Step is grown by (1+γ) and tempered by ν · H_{k-1} · λ / η_{k-1}.
class AccelGRAALOptimizer : public Optimizer {
public:
    AccelGRAALOptimizer(double eta0 = 1e-2, double theta = 10.0, double gamma = 1e-2)
        : eta0_(eta0), theta_(theta), gamma_(gamma) {
        double opg = 1.0 + gamma_;
        nu_ = gamma_ / (4.0 * theta_ * opg * opg);
    }

    std::string name() const override { return "accel-graal"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn & /*hessf*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        Vec x_k = x0, x_tilde = x0, x_bar = x0;
        double eta_k = eta0_, eta_km1 = eta0_;
        double H_k = eta0_, H_km1 = 0.0;

        Vec g_tilde = gradf(x_tilde); ++res.counters.g_calls;
        Vec best_x = x0;
        double best_f = f(x0); ++res.counters.f_calls;
        double opg = 1.0 + gamma_;

        if (stop.record_trajectory) {
            res.trajectory.push_back(x0);
            res.values.push_back(best_f);
            res.grad_norms.push_back(vec_norm(g_tilde));
        }

        auto consider = [&](const Vec &p) {
            double v = f(p); ++res.counters.f_calls;
            if (v < best_f) { best_f = v; best_x = p; }
        };

        for (size_t k = 1; k <= stop.max_iter; ++k) {
            double alpha = (opg * eta_k) / (H_k + opg * eta_k);
            Vec x_kp1 = vec_axpy(-eta_k, g_tilde, x_k);
            double beta = eta_k / (alpha * (H_k + opg * eta_k));
            Vec x_bar_new(x_tilde.size());
            for (size_t i = 0; i < x_tilde.size(); ++i)
                x_bar_new[i] = beta * x_tilde[i] + (1.0 - beta) * x_bar[i];
            // GRAAL extrapolation
            Vec x_hat = vec_axpy(theta_, vec_sub(x_kp1, x_k), x_kp1);
            Vec x_tilde_new(x_tilde.size());
            for (size_t i = 0; i < x_tilde.size(); ++i)
                x_tilde_new[i] = alpha * x_hat[i] + (1.0 - alpha) * x_bar_new[i];

            Vec g_tilde_new = gradf(x_tilde_new); ++res.counters.g_calls;
            Vec g_bar = gradf(x_bar_new); ++res.counters.g_calls;

            auto curvature = [&](const Vec &xa, const Vec &xb,
                                 const Vec &ga, const Vec &gb) {
                Vec gd = vec_sub(ga, gb);
                double gd2 = vec_dot(gd, gd);
                if (gd2 < 1e-12) return 1e4;
                double fa = f(xa); ++res.counters.f_calls;
                double fb = f(xb); ++res.counters.f_calls;
                double bf = fb - fa - vec_dot(ga, vec_sub(xb, xa));
                return 2.0 * bf / gd2;
            };
            double l1 = curvature(x_bar_new, x_tilde, g_bar, g_tilde);
            double l2 = curvature(x_bar_new, x_tilde_new, g_bar, g_tilde_new);
            double lam = std::min(l1, l2);

            double eta_grow = opg * eta_k;
            double eta_adapt = eta_grow;
            if (H_km1 > 0 && eta_km1 > 0 && lam > 0) {
                eta_adapt = nu_ * H_km1 * lam / eta_km1;
            }
            double eta_kp1 = std::min(eta_grow, eta_adapt);
            eta_kp1 = std::clamp(eta_kp1, 1e-7, 1e3);
            double H_kp1 = H_k + eta_kp1;

            consider(x_kp1);
            consider(x_bar_new);

            double gn = vec_norm(g_tilde_new);
            if (stop.record_trajectory) {
                res.trajectory.push_back(x_kp1);
                res.values.push_back(f(x_kp1)); ++res.counters.f_calls;
                res.grad_norms.push_back(gn);
            }
            if (gn < stop.grad_tol) {
                res.converged = true;
                res.iterations = k;
                res.x = best_x; res.f = best_f; res.grad_norm = gn;
                return res;
            }

            H_km1 = H_k; H_k = H_kp1;
            eta_km1 = eta_k; eta_k = eta_kp1;
            x_k = std::move(x_kp1);
            x_bar = std::move(x_bar_new);
            x_tilde = std::move(x_tilde_new);
            g_tilde = std::move(g_tilde_new);
        }
        res.iterations = stop.max_iter;
        res.x = best_x; res.f = best_f;
        res.grad_norm = vec_norm(g_tilde);
        return res;
    }

private:
    double eta0_, theta_, gamma_, nu_;
};

}  // namespace optlab
