#pragma once

#include "../../utils/types.h"

namespace optlab::funcs {

// f(x) = Σ_{i=0}^{n-2} [100(x_{i+1} - x_i^2)^2 + (1 - x_i)^2]
// Global minimum f(1,...,1) = 0.
struct Rosenbrock {
    static constexpr const char *kName = "rosenbrock";

    static double value(const Vec &x) {
        double s = 0.0;
        for (size_t i = 0; i + 1 < x.size(); ++i) {
            double a = x[i + 1] - x[i] * x[i];
            double b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }
        return s;
    }

    static Vec grad(const Vec &x) {
        size_t n = x.size();
        Vec g(n, 0.0);
        for (size_t i = 0; i + 1 < n; ++i) {
            double a = x[i + 1] - x[i] * x[i];
            g[i] += -400.0 * a * x[i] - 2.0 * (1.0 - x[i]);
            g[i + 1] += 200.0 * a;
        }
        return g;
    }

    static Mat hess(const Vec &x) {
        size_t n = x.size();
        Mat H(n, Vec(n, 0.0));
        for (size_t i = 0; i + 1 < n; ++i) {
            double a = x[i + 1] - x[i] * x[i];
            // d²/dx_i² of (100 a² + (1-x_i)²)
            H[i][i] += -400.0 * a + 800.0 * x[i] * x[i] + 2.0;
            // d²/dx_{i+1}²
            H[i + 1][i + 1] += 200.0;
            // cross
            H[i][i + 1] += -400.0 * x[i];
            H[i + 1][i] += -400.0 * x[i];
        }
        return H;
    }

    static Vec optimum(size_t n) { return Vec(n, 1.0); }
    static double optimum_value() { return 0.0; }
};

}  // namespace optlab::funcs
