#pragma once

#include "utils/types.h"

#include <string>

namespace optlab {

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual std::string name() const = 0;
    virtual OptimizationResult minimize(const ObjectiveFn &f, const GradFn &g,
                                        const HessFn &h, const Vec &x0,
                                        const StopCriteria &stop) = 0;
};

}  // namespace optlab
