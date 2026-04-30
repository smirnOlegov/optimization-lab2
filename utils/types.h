#pragma once

#include <functional>
#include <vector>

namespace optlab {

using Vec = std::vector<double>;
using Mat = std::vector<std::vector<double>>;

using ObjectiveFn = std::function<double(const Vec &)>;
using GradFn = std::function<Vec(const Vec &)>;
using HessFn = std::function<Mat(const Vec &)>;

struct Counters {
    long f_calls = 0;
    long g_calls = 0;
    long h_calls = 0;
};

struct OptimizationResult {
    Vec x;
    double f;
    size_t iterations = 0;
    bool converged = false;
    double grad_norm = 0.0;
    Counters counters;
    std::vector<Vec> trajectory;
    std::vector<double> values;
    std::vector<double> grad_norms;
};

struct StopCriteria {
    double grad_tol = 1e-6;
    double step_tol = 1e-12;
    double f_tol = 0.0;
    size_t max_iter = 5000;
    bool record_trajectory = true;
};

}  // namespace optlab
