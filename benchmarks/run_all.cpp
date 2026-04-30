// Runs every (function × dim × algorithm × start) combination and writes the
// outcome to results/summary.csv. Trajectories for the canonical 2D start are
// dumped to results/trajectories/<func>_<algo>.csv for plotting.
#include "../optimizer.h"
#include "../optimizers/bfgs.h"
#include "../optimizers/cg.h"
#include "../optimizers/lbfgs.h"
#include "../optimizers/newton.h"
#include "../optimizers/lab1/accel_graal.h"
#include "../optimizers/lab1/genetic.h"
#include "../optimizers/lab1/gradient_descent.h"
#include "../src/functions/desmos_func.h"
#include "../src/functions/rastrigin.h"
#include "../src/functions/rosenbrock.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace optlab;

struct Problem {
    std::string name;
    std::function<double(const Vec &)> f;
    std::function<Vec(const Vec &)> g;
    std::function<Mat(const Vec &)> h;
    std::function<Vec(size_t)> canonical_start;
    double f_star;
};

static std::vector<Problem> make_problems() {
    std::vector<Problem> ps;
    ps.push_back({"rosenbrock",
                  funcs::Rosenbrock::value, funcs::Rosenbrock::grad,
                  funcs::Rosenbrock::hess,
                  [](size_t n) { Vec x(n, 1.0); x[0] = -1.2; return x; },
                  funcs::Rosenbrock::optimum_value()});
    ps.push_back({"rastrigin",
                  funcs::Rastrigin::value, funcs::Rastrigin::grad,
                  funcs::Rastrigin::hess,
                  [](size_t n) { return Vec(n, 2.5); },
                  funcs::Rastrigin::optimum_value()});
    ps.push_back({"desmos",
                  funcs::DesmosFunc::value, funcs::DesmosFunc::grad,
                  funcs::DesmosFunc::hess,
                  [](size_t n) { return Vec(n, 1.7); },
                  funcs::DesmosFunc::optimum_value()});
    return ps;
}

using OptimizerFactory = std::function<std::unique_ptr<Optimizer>()>;

static std::vector<OptimizerFactory> make_factories() {
    return {
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<GradientDescentOptimizer>(1e-3); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<AccelGRAALOptimizer>(); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<GeneticOptimizer>(200, 500); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<CGOptimizer>(CGOptimizer::Beta::FR); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<CGOptimizer>(CGOptimizer::Beta::PRPlus); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<NewtonOptimizer>(); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<BFGSOptimizer>(); },
        []() -> std::unique_ptr<Optimizer> { return std::make_unique<LBFGSOptimizer>(10); },
    };
}

static void dump_trajectory(const fs::path &dir, const std::string &fname,
                            const std::string &algo, const OptimizationResult &r) {
    fs::create_directories(dir);
    std::ofstream out(dir / (fname + "_" + algo + ".csv"));
    out << "iter,f,gnorm";
    if (!r.trajectory.empty()) {
        for (size_t j = 0; j < r.trajectory.front().size(); ++j) out << ",x" << j;
    }
    out << "\n";
    for (size_t i = 0; i < r.trajectory.size(); ++i) {
        out << i << "," << r.values[i] << ","
            << (i < r.grad_norms.size() ? r.grad_norms[i] : 0.0);
        for (double v : r.trajectory[i]) out << "," << v;
        out << "\n";
    }
}

int main() {
    fs::create_directories("results");
    std::ofstream summary("results/summary.csv");
    summary << "func,n,algo,start_id,iterations,time_ms,f_calls,g_calls,h_calls,"
            << "f_final,grad_norm,converged\n";

    auto problems = make_problems();
    auto factories = make_factories();
    std::vector<size_t> dims = {2, 5, 10, 50};

    std::mt19937 rng(123);
    std::uniform_real_distribution<double> uni(-3.0, 3.0);
    constexpr int kRandomStarts = 10;

    for (const auto &p : problems) {
        for (size_t n : dims) {
            // start 0 = canonical; starts 1..K = random
            std::vector<Vec> starts;
            starts.push_back(p.canonical_start(n));
            for (int r = 0; r < kRandomStarts; ++r) {
                Vec x(n);
                for (size_t i = 0; i < n; ++i) x[i] = uni(rng);
                starts.push_back(std::move(x));
            }

            for (const auto &factory : factories) {
                for (size_t s = 0; s < starts.size(); ++s) {
                    auto opt = factory();
                    StopCriteria stop;
                    stop.max_iter = (opt->name() == "gd" || opt->name() == "genetic") ? 5000 : 2000;
                    stop.grad_tol = 1e-6;
                    stop.record_trajectory = (n == 2 && s == 0);

                    auto t0 = std::chrono::steady_clock::now();
                    auto res = opt->minimize(p.f, p.g, p.h, starts[s], stop);
                    auto t1 = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                    summary << p.name << "," << n << "," << opt->name() << ","
                            << s << "," << res.iterations << "," << ms << ","
                            << res.counters.f_calls << "," << res.counters.g_calls << ","
                            << res.counters.h_calls << "," << res.f << ","
                            << res.grad_norm << "," << (res.converged ? 1 : 0) << "\n";

                    if (n == 2 && s == 0) {
                        dump_trajectory("results/trajectories", p.name, opt->name(), res);
                    }
                }
            }
            std::printf("[done] %s n=%zu\n", p.name.c_str(), n);
        }
    }
    std::printf("Wrote results/summary.csv\n");
    return 0;
}
