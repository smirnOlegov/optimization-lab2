#pragma once

#include "../optimizer.h"
#include "../utils/line_search.h"
#include "../utils/linalg.h"

#include <string>

namespace optlab {

// Newton's method with Levenberg-style Hessian regularization and Armijo
// backtracking line search. If the regularized solve still fails or the
// resulting direction is not a descent direction, falls back to -∇f.
class NewtonOptimizer : public Optimizer {
public:
    std::string name() const override { return "newton"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn &hessf, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        Vec x = x0;
        double fx = f(x); ++res.counters.f_calls;
        Vec g = gradf(x); ++res.counters.g_calls;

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
            Mat H = hessf(x); ++res.counters.h_calls;
            Vec d;
            Vec rhs = vec_scale(-1.0, g);
            bool ok = solve_symmetric_modified(H, rhs, d);
            if (!ok || !vec_finite(d) || vec_dot(g, d) >= 0) {
                d = vec_scale(-1.0, g);
            }
            auto ls = line_search_armijo(f, res.counters, x, fx, g, d, 1.0);
            if (!ls.ok) {
                d = vec_scale(-1.0, g);
                ls = line_search_armijo(f, res.counters, x, fx, g, d, 1.0);
                if (!ls.ok) {
                    res.iterations = k;
                    res.x = x; res.f = fx; res.grad_norm = gn;
                    return res;
                }
            }
            x = vec_axpy(ls.alpha, d, x);
            fx = ls.f_new;
            g = gradf(x); ++res.counters.g_calls;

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
