#include "interface.hpp"

#ifdef RICO_HAVE_SWIFT
// The C adapter uses 64-bit CSC indices. Each cold call gets independent
// writable buffers because the solver can scale or permute its arguments.
extern "C" {
struct QP;
QP* new_problem(long, long, long, long*, long*, double*, long*, long*, double*,
                long*, long*, double*, double*, double*, double*);
long solve_problem(QP*);
long copy_solution(QP*, double*);
}
#endif

namespace native {
Result swift_sparse(const Sparse& p) {
#ifdef RICO_HAVE_SWIFT
    static_assert(sizeof(long) == 8);
    using CSC = Eigen::SparseMatrix<double, Eigen::ColMajor, long>;
    CSC P(p.P), A(p.A), G(p.G);
    V q(p.q), b(p.b), h(p.h);
    Result r;
    r.x.resize(q.size());
    auto* handle = new_problem(q.size(), h.size(), b.size(),
        P.outerIndexPtr(), P.innerIndexPtr(), P.valuePtr(),
        A.outerIndexPtr(), A.innerIndexPtr(), A.valuePtr(),
        G.outerIndexPtr(), G.innerIndexPtr(), G.valuePtr(), q.data(), h.data(), b.data());
    require(handle != nullptr, "QP_SETUP failed");
    const auto t = Clock::now();
    const auto code = solve_problem(handle);
    r.api = duration(t);
    r.code = int(code);
    r.iterations = int(copy_solution(handle,r.x.data()));
    r.ok = code == 0;
    return r;
#else
    (void)p;
    throw std::runtime_error("No qpSWIFT built");
#endif
}
}
