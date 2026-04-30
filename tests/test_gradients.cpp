// Verifies analytic gradients & Hessians against central differences.
#include "../src/functions/desmos_func.h"
#include "../src/functions/rastrigin.h"
#include "../src/functions/rosenbrock.h"
#include "../utils/numerical_grad.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace optlab;

static int g_failures = 0;

template <class Func>
static void check_gradient(const char *fname, const Vec &x, double tol = 1e-4) {
    auto f = [](const Vec &v) { return Func::value(v); };
    Vec ga = Func::grad(x);
    Vec gn = numerical_grad(f, x);
    for (size_t i = 0; i < x.size(); ++i) {
        double diff = std::abs(ga[i] - gn[i]);
        double scale = std::max(1.0, std::abs(gn[i]));
        if (diff > tol * scale) {
            std::fprintf(stderr, "[FAIL] %s grad[%zu]=%.6g num=%.6g diff=%.3g\n",
                         fname, i, ga[i], gn[i], diff);
            ++g_failures;
        }
    }
}

template <class Func>
static void check_hessian(const char *fname, const Vec &x, double tol = 1e-2) {
    auto f = [](const Vec &v) { return Func::value(v); };
    Mat Ha = Func::hess(x);
    Mat Hn = numerical_hess(f, x);
    for (size_t i = 0; i < x.size(); ++i) {
        for (size_t j = 0; j < x.size(); ++j) {
            double diff = std::abs(Ha[i][j] - Hn[i][j]);
            double scale = std::max(1.0, std::abs(Hn[i][j]));
            if (diff > tol * scale) {
                std::fprintf(stderr, "[FAIL] %s hess[%zu][%zu]=%.6g num=%.6g diff=%.3g\n",
                             fname, i, j, Ha[i][j], Hn[i][j], diff);
                ++g_failures;
            }
        }
    }
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dis(-1.5, 1.5);
    for (size_t n : {2u, 5u}) {
        for (int trial = 0; trial < 3; ++trial) {
            Vec x(n);
            for (size_t i = 0; i < n; ++i) x[i] = dis(rng);
            check_gradient<funcs::Rosenbrock>("rosenbrock", x);
            check_gradient<funcs::Rastrigin>("rastrigin", x);
            check_gradient<funcs::DesmosFunc>("desmos", x);
            check_hessian<funcs::Rosenbrock>("rosenbrock", x);
            check_hessian<funcs::Rastrigin>("rastrigin", x);
            check_hessian<funcs::DesmosFunc>("desmos", x);
        }
    }
    if (g_failures == 0) {
        std::printf("test_gradients: OK\n");
        return 0;
    }
    std::fprintf(stderr, "test_gradients: %d failures\n", g_failures);
    return 1;
}
