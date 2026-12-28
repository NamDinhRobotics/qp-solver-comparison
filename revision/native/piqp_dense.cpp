#include "interface.hpp"
#include <piqp/piqp.hpp>

namespace native {
Result piqp_dense(const Dense& p) {
    Result ans;
    piqp::DenseSolver<double> solver;
    require(!p.A.rows(), "unexpected condensed equality");
    solver.setup(p.P, p.q, piqp::nullopt, piqp::nullopt, p.G, piqp::nullopt, p.h);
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
