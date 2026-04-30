#pragma once

#include "../optimizer.h"
#include "../utils/line_search.h"
#include "../utils/linalg.h"

#include <string>

namespace optlab {

// BFGS quasi-Newton with strong-Wolfe line search. Stores the inverse Hessian
// approximation H_k explicitly and updates via the rank-2 BFGS formula.
class BFGSOptimizer : public Optimizer {
public:
    std::string name() const override { return "bfgs"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn & /*hessf*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        const size_t n = x0.size();
        Vec x = x0;
        double fx = f(x); ++res.counters.f_calls;
        Vec g = gradf(x); ++res.counters.g_calls;
        Mat Hinv = mat_identity(n);

        if (stop.record_trajectory) {
            res.trajectory.push_back(x);
            res.values.push_back(fx);
            res.grad_norms.push_back(vec_norm(g));
        }

        for (size_t k = 0; k < stop.max_iter; ++k) {
            double gn = vec_norm(g);
            if (gn < stop.grad_tol) {
                res.converged = true;
                res.iterations = k;
                res.x = x; res.f = fx; res.grad_norm = gn;
                return res;
            }
            Vec d = vec_scale(-1.0, mat_vec(Hinv, g));
            if (vec_dot(g, d) >= 0) {
                Hinv = mat_identity(n);
                d = vec_scale(-1.0, g);
            }
            auto ls = line_search_wolfe(f, gradf, res.counters, x, fx, g, d);
            if (!ls.ok) {
                Hinv = mat_identity(n);
                d = vec_scale(-1.0, g);
                ls = line_search_wolfe(f, gradf, res.counters, x, fx, g, d);
                if (!ls.ok) {
                    res.iterations = k;
                    res.x = x; res.f = fx; res.grad_norm = gn;
                    return res;
                }
            }
            Vec x_new = vec_axpy(ls.alpha, d, x);
            Vec g_new = std::move(ls.g_new);
            double f_new = ls.f_new;

            Vec s = vec_sub(x_new, x);
            Vec y = vec_sub(g_new, g);
            double sy = vec_dot(s, y);
            if (sy > 1e-12) {
                double rho = 1.0 / sy;
                // Hinv ← (I - ρ s yᵀ) Hinv (I - ρ y sᵀ) + ρ s sᵀ
                // Compute v = Hinv y, then update.
                Vec Hy = mat_vec(Hinv, y);
                double yHy = vec_dot(y, Hy);
                // Hinv_new[i][j] = Hinv[i][j] - ρ(s[i]Hy[j] + Hy[i]s[j]) + (ρ²yHy + ρ) s[i]s[j]
                double coef = rho * rho * yHy + rho;
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < n; ++j) {
                        Hinv[i][j] += -rho * (s[i] * Hy[j] + Hy[i] * s[j]) + coef * s[i] * s[j];
                    }
                }
            }

            x = std::move(x_new); g = std::move(g_new); fx = f_new;

            if (stop.record_trajectory) {
                res.trajectory.push_back(x);
                res.values.push_back(fx);
                res.grad_norms.push_back(vec_norm(g));
            }
        }
        res.iterations = stop.max_iter;
        res.x = x; res.f = fx; res.grad_norm = vec_norm(g);
        return res;
    }
};

}  // namespace optlab
