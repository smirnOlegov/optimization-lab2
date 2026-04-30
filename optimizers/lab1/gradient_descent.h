#pragma once

#include "../../optimizer.h"
#include "../../utils/linalg.h"

#include <string>

namespace optlab {

// Plain gradient descent with constant learning rate — ported from lab1
// (originally implemented over ConstructiveReal). Uses analytic gradient when
// available, otherwise the caller can supply a numerical-grad wrapper.
class GradientDescentOptimizer : public Optimizer {
public:
    explicit GradientDescentOptimizer(double lr = 1e-3) : lr_(lr) {}

    std::string name() const override { return "gd"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn &gradf,
                                const HessFn & /*hessf*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        Vec x = x0;
        double fx = f(x); ++res.counters.f_calls;

        if (stop.record_trajectory) {
            res.trajectory.push_back(x);
            res.values.push_back(fx);
        }

        for (size_t k = 0; k < stop.max_iter; ++k) {
            Vec g = gradf(x); ++res.counters.g_calls;
            double gn = vec_norm(g);
            if (stop.record_trajectory) res.grad_norms.push_back(gn);
            if (gn < stop.grad_tol) {
                res.converged = true;
                res.iterations = k;
                res.x = x; res.f = fx; res.grad_norm = gn;
                return res;
            }
            x = vec_axpy(-lr_, g, x);
            fx = f(x); ++res.counters.f_calls;
            if (stop.record_trajectory) {
                res.trajectory.push_back(x);
                res.values.push_back(fx);
            }
        }
        res.iterations = stop.max_iter;
        res.x = x; res.f = fx;
        Vec g = gradf(x); ++res.counters.g_calls;
        res.grad_norm = vec_norm(g);
        return res;
    }

private:
    double lr_;
};

}  // namespace optlab
