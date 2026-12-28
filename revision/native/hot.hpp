#pragma once
#include "interface.hpp"
#include <qpOASES.hpp>

namespace native {
using Row = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// qpOASES borrows H and G. Each fresh call owns a writable copy of H.
// Preserve these buffers across the entire parametric chain.
struct HotChain {
    Row H, G;
    V lo, hi;
    qpOASES::QProblem qp;
    int mask;
    HotChain(const Dense&, int);
    Result step(const V&, bool initialize);
    V multipliers(int& code) const;
};
}
