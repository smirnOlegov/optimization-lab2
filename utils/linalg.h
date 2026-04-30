#pragma once

#include "types.h"

#include <cassert>
#include <cmath>
#include <stdexcept>

namespace optlab {

inline Vec vec_zeros(size_t n) { return Vec(n, 0.0); }

inline Vec vec_add(const Vec &a, const Vec &b) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
}

inline Vec vec_sub(const Vec &a, const Vec &b) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i];
    return r;
}

inline Vec vec_scale(double s, const Vec &a) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = s * a[i];
    return r;
}

inline Vec vec_axpy(double a, const Vec &x, const Vec &y) {
    Vec r(x.size());
    for (size_t i = 0; i < x.size(); ++i) r[i] = a * x[i] + y[i];
    return r;
}

inline double vec_dot(const Vec &a, const Vec &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline double vec_norm(const Vec &a) { return std::sqrt(vec_dot(a, a)); }

inline Mat mat_identity(size_t n) {
    Mat I(n, Vec(n, 0.0));
    for (size_t i = 0; i < n; ++i) I[i][i] = 1.0;
    return I;
}

inline Vec mat_vec(const Mat &A, const Vec &x) {
    size_t n = A.size();
    Vec r(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < n; ++j) s += A[i][j] * x[j];
        r[i] = s;
    }
    return r;
}

// Solve A x = b for symmetric A using LDL^T with diagonal regularization fallback.
// Returns false if A is too ill-conditioned even after regularization.
inline bool solve_symmetric(Mat A, const Vec &b, Vec &x, double reg = 0.0) {
    const size_t n = A.size();
    if (reg > 0.0) {
        for (size_t i = 0; i < n; ++i) A[i][i] += reg;
    }
    // LDLT (no pivoting; assumes symmetric A; fallback caller bumps reg).
    Mat L(n, Vec(n, 0.0));
    Vec D(n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        double sum = A[j][j];
        for (size_t k = 0; k < j; ++k) sum -= L[j][k] * L[j][k] * D[k];
        D[j] = sum;
        if (std::abs(D[j]) < 1e-14) return false;
        L[j][j] = 1.0;
        for (size_t i = j + 1; i < n; ++i) {
            double s = A[i][j];
            for (size_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k] * D[k];
            L[i][j] = s / D[j];
        }
    }
    // Forward solve L y = b
    Vec y(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = b[i];
        for (size_t k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s;
    }
    // D z = y
    Vec z(n, 0.0);
    for (size_t i = 0; i < n; ++i) z[i] = y[i] / D[i];
    // L^T x = z
    x.assign(n, 0.0);
    for (size_t i = n; i-- > 0;) {
        double s = z[i];
        for (size_t k = i + 1; k < n; ++k) s -= L[k][i] * x[k];
        x[i] = s;
    }
    return true;
}

// Try to solve A x = b; if A not PD, regularize with τI for increasing τ until success.
// Returns x and the τ used.
inline bool solve_symmetric_modified(const Mat &A, const Vec &b, Vec &x, double *tau_used = nullptr) {
    double tau = 0.0;
    if (solve_symmetric(A, b, x, 0.0)) {
        if (tau_used) *tau_used = 0.0;
        return true;
    }
    tau = 1e-6;
    for (int k = 0; k < 30; ++k) {
        if (solve_symmetric(A, b, x, tau)) {
            if (tau_used) *tau_used = tau;
            return true;
        }
        tau *= 10.0;
    }
    return false;
}

// Check if all elements of x are finite.
inline bool vec_finite(const Vec &x) {
    for (double v : x) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

}  // namespace optlab
