#pragma once

#include "types.h"

#include <cmath>

namespace optlab {

// Central differences for gradient.
inline Vec numerical_grad(const ObjectiveFn &f, const Vec &x, double h = 1e-6) {
    Vec g(x.size(), 0.0);
    Vec xp = x, xm = x;
    for (size_t i = 0; i < x.size(); ++i) {
        double step = h * std::max(1.0, std::abs(x[i]));
        xp[i] = x[i] + step;
        xm[i] = x[i] - step;
        g[i] = (f(xp) - f(xm)) / (2.0 * step);
        xp[i] = xm[i] = x[i];
    }
    return g;
}

// Central differences for Hessian (n^2 evaluations).
inline Mat numerical_hess(const ObjectiveFn &f, const Vec &x, double h = 1e-4) {
    size_t n = x.size();
    Mat H(n, Vec(n, 0.0));
    double f0 = f(x);
    Vec xp = x;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            double hi = h * std::max(1.0, std::abs(x[i]));
            double hj = h * std::max(1.0, std::abs(x[j]));
            if (i == j) {
                xp = x; xp[i] += hi;
                double fp = f(xp);
                xp = x; xp[i] -= hi;
                double fm = f(xp);
                H[i][i] = (fp - 2 * f0 + fm) / (hi * hi);
            } else {
                xp = x; xp[i] += hi; xp[j] += hj; double fpp = f(xp);
                xp = x; xp[i] += hi; xp[j] -= hj; double fpm = f(xp);
                xp = x; xp[i] -= hi; xp[j] += hj; double fmp = f(xp);
                xp = x; xp[i] -= hi; xp[j] -= hj; double fmm = f(xp);
                double v = (fpp - fpm - fmp + fmm) / (4 * hi * hj);
                H[i][j] = H[j][i] = v;
            }
        }
    }
    return H;
}

}  // namespace optlab
