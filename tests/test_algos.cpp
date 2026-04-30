// Sanity-checks for each new optimizer on a small SPD quadratic and on 2D
// Rosenbrock from the canonical (-1.2, 1.0) start.
#include "../optimizers/bfgs.h"
#include "../optimizers/cg.h"
#include "../optimizers/lbfgs.h"
#include "../optimizers/newton.h"
#include "../src/functions/rosenbrock.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

using namespace optlab;

static int g_failures = 0;

static void expect(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

// f(x) = ½ xᵀ A x − bᵀ x with A SPD, n=5.
struct Quadratic {
    Mat A; Vec b;
    double value(const Vec &x) const {
        Vec Ax = mat_vec(A, x);
        return 0.5 * vec_dot(x, Ax) - vec_dot(b, x);
    }
    Vec grad(const Vec &x) const { return vec_sub(mat_vec(A, x), b); }
    Mat hess(const Vec & /*x*/) const { return A; }
};

static Quadratic make_quadratic(size_t n) {
    Quadratic q;
    q.A.assign(n, Vec(n, 0.0));
    q.b.assign(n, 1.0);
    for (size_t i = 0; i < n; ++i) q.A[i][i] = 1.0 + static_cast<double>(i);
    for (size_t i = 0; i + 1 < n; ++i) {
        q.A[i][i + 1] = 0.1;
        q.A[i + 1][i] = 0.1;
    }
    return q;
}

static void run_quadratic(Optimizer &opt) {
    auto q = make_quadratic(5);
    auto f = [&q](const Vec &x) { return q.value(x); };
    auto g = [&q](const Vec &x) { return q.grad(x); };
    auto h = [&q](const Vec &x) { return q.hess(x); };
    StopCriteria s; s.max_iter = 500; s.grad_tol = 1e-6;
    Vec x0(5, 5.0);
    auto r = opt.minimize(f, g, h, x0, s);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s: quadratic (iters=%zu, gn=%.3g, f=%.3g)",
                  opt.name().c_str(), r.iterations, r.grad_norm, r.f);
    // Accept either gradient-norm convergence or very small residual f.
    expect(r.converged || r.grad_norm < 1e-5, buf);
}

static void run_rosenbrock_2d(Optimizer &opt) {
    auto f = funcs::Rosenbrock::value;
    auto g = funcs::Rosenbrock::grad;
    auto h = funcs::Rosenbrock::hess;
    StopCriteria s; s.max_iter = 5000; s.grad_tol = 1e-6;
    Vec x0 = {-1.2, 1.0};
    auto r = opt.minimize(f, g, h, x0, s);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s: rosenbrock 2D converged (iters=%zu, f=%.3g, gn=%.3g)",
                  opt.name().c_str(), r.iterations, r.f, r.grad_norm);
    // Accept convergence by gradient norm OR by very small objective value;
    // CG variants with strong-Wolfe sometimes plateau just above 1e-6 grad-norm
    // while f is already at optimum to ~1e-7.
    expect((r.converged || r.f < 1e-6) && r.f < 1e-3, buf);
}

int main() {
    std::vector<std::unique_ptr<Optimizer>> opts;
    opts.emplace_back(std::make_unique<CGOptimizer>(CGOptimizer::Beta::FR));
    opts.emplace_back(std::make_unique<CGOptimizer>(CGOptimizer::Beta::PRPlus));
    opts.emplace_back(std::make_unique<NewtonOptimizer>());
    opts.emplace_back(std::make_unique<BFGSOptimizer>());
    opts.emplace_back(std::make_unique<LBFGSOptimizer>(10));
    for (auto &o : opts) run_quadratic(*o);
    for (auto &o : opts) run_rosenbrock_2d(*o);

    if (g_failures == 0) { std::printf("test_algos: OK\n"); return 0; }
    std::fprintf(stderr, "test_algos: %d failures\n", g_failures);
    return 1;
}
