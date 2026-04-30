#pragma once

#include "linalg.h"
#include "types.h"

#include <algorithm>
#include <cmath>

namespace optlab {

struct LineSearchResult {
    double alpha = 0.0;
    double f_new = 0.0;
    Vec g_new;        // gradient at x + alpha*d (only filled by Wolfe)
    bool ok = false;
};

// Backtracking with Armijo (sufficient decrease) condition.
//   f(x + α d) ≤ f(x) + c1·α·∇f(x)·d
inline LineSearchResult line_search_armijo(const ObjectiveFn &f, Counters &cnt,
                                           const Vec &x, double fx, const Vec &g,
                                           const Vec &d, double alpha0 = 1.0,
                                           double c1 = 1e-4, double rho = 0.5,
                                           int max_steps = 50) {
    LineSearchResult r;
    double slope = vec_dot(g, d);
    if (slope >= 0) {  // not a descent direction
        return r;
    }
    double a = alpha0;
    for (int i = 0; i < max_steps; ++i) {
        Vec xn = vec_axpy(a, d, x);
        double fn = f(xn); ++cnt.f_calls;
        if (std::isfinite(fn) && fn <= fx + c1 * a * slope) {
            r.alpha = a;
            r.f_new = fn;
            r.ok = true;
            return r;
        }
        a *= rho;
    }
    return r;
}

// Strong Wolfe line search (Nocedal & Wright Alg. 3.5/3.6 — zoom).
//   Armijo: f(x+αd) ≤ f(x) + c1·α·g·d
//   Curvature: |∇f(x+αd)·d| ≤ c2·|g·d|
inline LineSearchResult line_search_wolfe(const ObjectiveFn &f, const GradFn &gradf,
                                          Counters &cnt, const Vec &x, double fx,
                                          const Vec &g, const Vec &d,
                                          double alpha_max = 10.0, double c1 = 1e-4,
                                          double c2 = 0.9, int max_iter = 30) {
    LineSearchResult r;
    double phi0 = fx;
    double dphi0 = vec_dot(g, d);
    if (dphi0 >= 0) return r;

    auto phi = [&](double a, double &dphi_out, Vec &g_out) {
        Vec xn = vec_axpy(a, d, x);
        double fn = f(xn); ++cnt.f_calls;
        Vec gn = gradf(xn); ++cnt.g_calls;
        dphi_out = vec_dot(gn, d);
        g_out = std::move(gn);
        return fn;
    };

    auto zoom = [&](double a_lo, double a_hi, double f_lo, double dphi_lo) -> LineSearchResult {
        (void)dphi_lo;
        LineSearchResult z;
        for (int i = 0; i < max_iter; ++i) {
            double a = 0.5 * (a_lo + a_hi);
            double dphi_a; Vec g_a;
            double f_a = phi(a, dphi_a, g_a);
            if (!std::isfinite(f_a) || f_a > phi0 + c1 * a * dphi0 || f_a >= f_lo) {
                a_hi = a;
            } else {
                if (std::abs(dphi_a) <= -c2 * dphi0) {
                    z.alpha = a; z.f_new = f_a; z.g_new = std::move(g_a); z.ok = true;
                    return z;
                }
                if (dphi_a * (a_hi - a_lo) >= 0) a_hi = a_lo;
                a_lo = a; f_lo = f_a; dphi_lo = dphi_a;
            }
        }
        return z;
    };

    double a_prev = 0.0;
    double f_prev = phi0;
    double dphi_prev = dphi0;
    double a = 1.0;
    if (a > alpha_max) a = alpha_max;
    for (int i = 0; i < max_iter; ++i) {
        double dphi_a; Vec g_a;
        double f_a = phi(a, dphi_a, g_a);
        if (!std::isfinite(f_a) || f_a > phi0 + c1 * a * dphi0 ||
            (i > 0 && f_a >= f_prev)) {
            return zoom(a_prev, a, f_prev, dphi_prev);
        }
        if (std::abs(dphi_a) <= -c2 * dphi0) {
            r.alpha = a; r.f_new = f_a; r.g_new = std::move(g_a); r.ok = true;
            return r;
        }
        if (dphi_a >= 0) {
            return zoom(a, a_prev, f_a, dphi_a);
        }
        a_prev = a; f_prev = f_a; dphi_prev = dphi_a;
        a = std::min(2.0 * a, alpha_max);
    }
    return r;
}

}  // namespace optlab
