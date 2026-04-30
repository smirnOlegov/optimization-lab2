#pragma once

#include "../../utils/types.h"

#include <cmath>

namespace optlab::funcs {

// f(x) = 10n + Σ [x_i^2 - 10 cos(2π x_i)]
// Global minimum f(0,...,0) = 0.
struct Rastrigin {
    static constexpr const char *kName = "rastrigin";
    static constexpr double kA = 10.0;

    static double value(const Vec &x) {
        const double tau = 2.0 * M_PI;
        double s = kA * static_cast<double>(x.size());
        for (double xi : x) s += xi * xi - kA * std::cos(tau * xi);
        return s;
    }

    static Vec grad(const Vec &x) {
        const double tau = 2.0 * M_PI;
        Vec g(x.size(), 0.0);
        for (size_t i = 0; i < x.size(); ++i) {
            g[i] = 2.0 * x[i] + kA * tau * std::sin(tau * x[i]);
        }
        return g;
    }

    static Mat hess(const Vec &x) {
        const double tau = 2.0 * M_PI;
        size_t n = x.size();
        Mat H(n, Vec(n, 0.0));
        for (size_t i = 0; i < n; ++i) {
            H[i][i] = 2.0 + kA * tau * tau * std::cos(tau * x[i]);
        }
        return H;
    }

    static Vec optimum(size_t n) { return Vec(n, 0.0); }
    static double optimum_value() { return 0.0; }
};

}  // namespace optlab::funcs
