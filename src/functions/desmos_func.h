#pragma once

#include "../../utils/types.h"
#include "../../utils/numerical_grad.h"

#include <cmath>

namespace optlab::funcs {

// Function from https://www.desmos.com/3d/cfh7o2ckkx:
//   f(x,y) = [( x(round(sin(10y)) + 2) )² + y - 10]²
//           + [x + (y(round(sin(7x)) + 2))² - 7]²
//
// Note: round(sin(...)) is not differentiable, so grad/hess use numerical
// (central differences). For n > 2, we extend separably: apply the same
// computation to pairs of consecutive coordinates.
struct DesmosFunc {
    static constexpr const char *kName = "desmos";

    static double value(const Vec &x) {
        if (x.size() < 2) return 1e20;
        double xx = x[0], yy = x[1];

        // Term 1: ( x(round(sin(10y)) + 2) )² + y - 10
        double sin10y = std::sin(10.0 * yy);
        double round_sin10y = std::round(sin10y);
        double t1 = xx * (round_sin10y + 2.0);
        double t1_sq_plus_y = t1 * t1 + yy - 10.0;
        double part1 = t1_sq_plus_y * t1_sq_plus_y;

        // Term 2: x + (y(round(sin(7x)) + 2))² - 7
        double sin7x = std::sin(7.0 * xx);
        double round_sin7x = std::round(sin7x);
        double t2 = yy * (round_sin7x + 2.0);
        double part2_inner = xx + t2 * t2 - 7.0;
        double part2 = part2_inner * part2_inner;

        double result = part1 + part2;

        // For n > 2, extend separably to remaining pairs.
        for (size_t i = 2; i + 1 < x.size(); i += 2) {
            result += value({x[i], x[i + 1]});
        }
        if (x.size() % 2 == 1) {
            // Odd final coordinate: treat as single variable (dummy pair).
            result += x.back() * x.back();
        }

        return result;
    }

    static Vec grad(const Vec &x) {
        // Use numerical gradient due to non-differentiable round(sin(...))
        return numerical_grad([](const Vec &v) { return value(v); }, x, 1e-5);
    }

    static Mat hess(const Vec &x) {
        // Use numerical Hessian
        return numerical_hess([](const Vec &v) { return value(v); }, x, 1e-4);
    }

    static Vec optimum(size_t n) {
        // Unknown; for 2D, global minimum is somewhere near (0, 0) but exact value
        // depends on the round(sin(...)) structure.
        return Vec(n, 0.0);  // placeholder
    }
    static double optimum_value() { return 0.0; }  // placeholder
};

}  // namespace optlab::funcs
