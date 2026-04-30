#pragma once

#include "../optimizer.h"
#include "../utils/line_search.h"
#include "../utils/linalg.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace optlab {

// Nonlinear Conjugate Gradient with Fletcher-Reeves or Polak-Ribiere+ updates
// and strong-Wolfe line search. Restarts when β < 0 (PR+) or every n iterations
// to recover from loss of conjugacy.
class CGOptimizer : public Optimizer {
public:
    enum class Beta { FR, PRPlus };

    CGOptimizer(Beta beta) : beta_(beta) {}

    std::string name() const override {
        return beta_ == Beta::FR ? "cg-fr" : "cg-pr+";
    }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn & /*hessf*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        Vec x = x0;
        double fx = f(x); ++res.counters.f_calls;
        Vec g = gradf(x); ++res.counters.g_calls;
        Vec d = vec_scale(-1.0, g);
        const size_t n = x.size();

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
            auto ls = line_search_wolfe(f, gradf, res.counters, x, fx, g, d);
            if (!ls.ok) {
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

            double beta = 0.0;
            double gg_old = vec_dot(g, g);
            if (gg_old > 0) {
                if (beta_ == Beta::FR) {
                    beta = vec_dot(g_new, g_new) / gg_old;
                } else {  // PR+
                    Vec y = vec_sub(g_new, g);
                    beta = std::max(0.0, vec_dot(g_new, y) / gg_old);
                }
            }
            // periodic restart
            if (k % n == n - 1) beta = 0.0;
            d = vec_axpy(beta, d, vec_scale(-1.0, g_new));

            x = std::move(x_new);
            g = std::move(g_new);
            fx = f_new;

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

private:
    Beta beta_;
};

}  // namespace optlab
