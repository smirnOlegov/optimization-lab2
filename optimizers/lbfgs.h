#pragma once

#include "../optimizer.h"
#include "../utils/line_search.h"
#include "../utils/linalg.h"

#include <deque>
#include <string>

namespace optlab {

// Limited-memory BFGS (Nocedal two-loop recursion) keeping the most recent m
// (s, y) pairs. Uses strong-Wolfe line search.
class LBFGSOptimizer : public Optimizer {
public:
    explicit LBFGSOptimizer(size_t memory = 10) : m_(memory) {}

    std::string name() const override { return "l-bfgs"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn & /*hessf*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        Vec x = x0;
        double fx = f(x); ++res.counters.f_calls;
        Vec g = gradf(x); ++res.counters.g_calls;

        std::deque<Vec> S, Y;
        std::deque<double> rho;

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

            // Two-loop recursion to compute d = -H_k g
            Vec q = g;
            std::vector<double> alpha(S.size(), 0.0);
            for (int i = static_cast<int>(S.size()) - 1; i >= 0; --i) {
                alpha[i] = rho[i] * vec_dot(S[i], q);
                q = vec_axpy(-alpha[i], Y[i], q);
            }
            double gamma = 1.0;
            if (!S.empty()) {
                double sy = vec_dot(S.back(), Y.back());
                double yy = vec_dot(Y.back(), Y.back());
                if (yy > 0) gamma = sy / yy;
            }
            Vec r = vec_scale(gamma, q);
            for (size_t i = 0; i < S.size(); ++i) {
                double beta = rho[i] * vec_dot(Y[i], r);
                r = vec_axpy(alpha[i] - beta, S[i], r);
            }
            Vec d = vec_scale(-1.0, r);
            if (vec_dot(g, d) >= 0) d = vec_scale(-1.0, g);

            auto ls = line_search_wolfe(f, gradf, res.counters, x, fx, g, d);
            if (!ls.ok) {
                S.clear(); Y.clear(); rho.clear();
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
                if (S.size() == m_) { S.pop_front(); Y.pop_front(); rho.pop_front(); }
                S.push_back(std::move(s));
                Y.push_back(std::move(y));
                rho.push_back(1.0 / sy);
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

private:
    size_t m_;
};

}  // namespace optlab
