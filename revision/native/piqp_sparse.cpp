#include "interface.hpp"
#include <piqp/piqp.hpp>

namespace native {
Result piqp_sparse(const Sparse& p) {
    Result ans;
    piqp::SparseSolver<double> solver;
    solver.setup(p.P, p.q, p.A, p.b, p.G, piqp::nullopt, p.h);
    const auto t = Clock::now();
    const auto code = solver.solve();
    ans.api = duration(t);
    ans.code = int(code);
    ans.iterations = int(solver.result().info.iter);
    ans.ok = code == piqp::PIQP_SOLVED;
    if (ans.ok) ans.x = solver.result().x;
    return ans;
}
}
