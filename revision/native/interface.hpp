#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace native {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using S = Eigen::SparseMatrix<double>;
using Clock = std::chrono::steady_clock;
using ns = std::int64_t;
static_assert(Clock::is_steady);
static_assert(sizeof(double) == 8 && sizeof(int) == 4);
inline ns duration(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
inline void require(bool v, const char* what) {
    if (!v) throw std::runtime_error(what);
}

template<typename Mat>
struct QP {
    Mat P, A, G;
    V q, b, h;
};
using Dense = QP<M>;
using Sparse = QP<S>;
enum Method { PIQP_sparse=0, PIQP_dense, qpmad_cold, eiquadprog_cold, qpOASES_cold, qpOASES_hot, qpSWIFT_sparse };
enum Mode { prepared=0, cached, rebuild, option_study, fixed_tail, changed_tail };
constexpr int n_options=10, all_mpc=(1<<n_options)-1;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Result {
    V x, dual;
    int code = -999, primal_code = -1, iterations = -1, mask = -1, dual_code = -1;
    bool ok = false;
    ns api = -1;
};

Result piqp_sparse(const Sparse&);
Result piqp_dense(const Dense&);
Result solve_dense(Method, const Dense&, int mask);
Result swift_sparse(const Sparse&);
void print_options();
struct HotChain;
}
