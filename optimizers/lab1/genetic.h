#pragma once

#include "../../optimizer.h"
#include "../../utils/linalg.h"

#include <algorithm>
#include <random>
#include <string>

namespace optlab {

// Genetic algorithm with arithmetic crossover, per-gene Gaussian mutation, and
// elitism — ported from lab1. Gradient-free; provided for cross-comparison
// against the gradient-based methods on multimodal landscapes.
class GeneticOptimizer : public Optimizer {
public:
    GeneticOptimizer(int pop_size = 200, int max_generations = 1000,
                     double init_range = 5.0, unsigned seed = 42)
        : pop_(pop_size), gens_(max_generations), range_(init_range), seed_(seed) {}

    std::string name() const override { return "genetic"; }

    OptimizationResult minimize(const ObjectiveFn &f, const GradFn & /*g*/,
                                const HessFn & /*h*/, const Vec &x0,
                                const StopCriteria &stop) override {
        OptimizationResult res;
        const size_t dim = x0.size();
        std::mt19937 rng(seed_);
        std::uniform_real_distribution<double> start_dis(-range_, range_);
        std::normal_distribution<double> mut_dis(0.0, 0.05 * range_);
        std::uniform_real_distribution<double> alpha_dis(-0.1, 1.1);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        std::vector<Vec> pop(pop_, Vec(dim, 0.0));
        // Seed first individual with x0, rest random.
        pop[0] = x0;
        for (int i = 1; i < pop_; ++i)
            for (size_t j = 0; j < dim; ++j) pop[i][j] = start_dis(rng);

        auto eval_pop = [&]() {
            std::vector<std::pair<double, int>> fit(pop_);
            for (int i = 0; i < pop_; ++i) {
                fit[i] = {f(pop[i]), i};
                ++res.counters.f_calls;
            }
            std::sort(fit.begin(), fit.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
            return fit;
        };

        auto fit = eval_pop();
        Vec best_x = pop[fit.front().second];
        double best_f = fit.front().first;

        if (stop.record_trajectory) {
            res.trajectory.push_back(best_x);
            res.values.push_back(best_f);
            res.grad_norms.push_back(0.0);
        }

        const size_t max_g = std::min<size_t>(stop.max_iter, gens_);
        for (size_t g = 1; g <= max_g; ++g) {
            std::vector<Vec> next;
            next.reserve(pop_);
            int elites = std::max(1, pop_ / 10);
            for (int i = 0; i < elites; ++i) next.push_back(pop[fit[i].second]);

            std::uniform_int_distribution<int> tour(0, pop_ - 1);
            auto select = [&]() {
                int best = tour(rng);
                for (int t = 0; t < 3; ++t) {
                    int c = tour(rng);
                    if (c < best) best = c;
                }
                return pop[fit[best].second];
            };
            while (static_cast<int>(next.size()) < pop_) {
                Vec p1 = select();
                Vec p2 = select();
                Vec child(dim, 0.0);
                for (size_t i = 0; i < dim; ++i) {
                    double a = alpha_dis(rng);
                    child[i] = a * p1[i] + (1.0 - a) * p2[i];
                    if (u01(rng) < 1.0 / dim) child[i] += mut_dis(rng);
                }
                next.push_back(std::move(child));
            }
            pop = std::move(next);
            fit = eval_pop();
            double cur_best = fit.front().first;
            if (cur_best < best_f) {
                best_f = cur_best;
                best_x = pop[fit.front().second];
            }
            if (stop.record_trajectory) {
                res.trajectory.push_back(best_x);
                res.values.push_back(best_f);
                res.grad_norms.push_back(0.0);
            }
            if (best_f < stop.grad_tol) {  // proxy: hit the optimum value
                res.converged = true;
                res.iterations = g;
                res.x = best_x; res.f = best_f;
                return res;
            }
        }
        res.iterations = max_g;
        res.x = best_x; res.f = best_f;
        return res;
    }

private:
    int pop_, gens_;
    double range_;
    unsigned seed_;
};

}  // namespace optlab
