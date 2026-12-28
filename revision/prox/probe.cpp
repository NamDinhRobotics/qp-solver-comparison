// One condensed QP per process, with and without observation of the stopping test.
#include "trace.hpp"
#include <iomanip>
#include <limits>
#include <string>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#if AUDIT_SPARSE
#include <proxsuite/proxqp/sparse/sparse.hpp>
#else
#include <proxsuite/proxqp/dense/dense.hpp>
#endif

using Status = proxsuite::proxqp::QPSolverOutput;
using Vector = Eigen::VectorXd;
using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

static const char* status_name(Status s) {
  switch (s) {
    case Status::PROXQP_SOLVED: return "solved";
    case Status::PROXQP_PRIMAL_INFEASIBLE: return "primal_infeasible";
    case Status::PROXQP_DUAL_INFEASIBLE: return "dual_infeasible";
    case Status::PROXQP_MAX_ITER_REACHED: return "max_iter";
    case Status::PROXQP_SOLVED_CLOSEST_PRIMAL_FEASIBLE: return "closest_feasible";
    case Status::PROXQP_NOT_RUN: return "not_run";
  }
  throw std::runtime_error("Unexpected status");
}

template <class M>
void read_data(M& v) {
  std::cin.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
  if (!std::cin || !v.allFinite()) throw std::runtime_error("Invalid matrix input");
}

int main(int argc, char** argv) try {
  if (argc != 7) throw std::invalid_argument("n m finite ruiz eps|default signed_support");
  const int n = std::stoi(argv[1]);
  const int m = std::stoi(argv[2]);
  const bool bounded = std::stoi(argv[3]) != 0;
  const bool ruiz = std::stoi(argv[4]) != 0;
  const std::string eps = argv[5];
  audit::signed_support = std::stoi(argv[6]) != 0;
  if (!AUDIT_TRACE && audit::signed_support) throw std::invalid_argument("Pristine binary");
  if (n < 1 || m < 1 || n > 1000 || m > 2000) throw std::invalid_argument("Bad dimensions");
  static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "Need binary64");
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
  Dense H(n,n), C(m,n);
  Vector g(n), u(m), l(m);
  read_data(H);
  read_data(g);
  read_data(C);
  read_data(u);
  if (bounded) read_data(l);
  if (std::cin.peek() != EOF) throw std::runtime_error("Unexpected trailing input");

#if AUDIT_SPARSE
  proxsuite::proxqp::sparse::QP<double, int> qp(n, 0, m);
  Eigen::SparseMatrix<double> HH = H.sparseView(), CC = C.sparseView();
#else
  proxsuite::proxqp::dense::QP<double> qp(n, 0, m);
  const auto& HH = H;
  const auto& CC = C;
#endif
  const double shipped_eps = qp.settings.eps_primal_inf;
  if (eps != "default") qp.settings.eps_primal_inf = std::stod(eps);
  if (qp.settings.compute_timings || qp.settings.verbose) throw std::logic_error("Unexpected defaults");
  using proxsuite::nullopt;
#if AUDIT_SPARSE
  // sparse::Model's l vector is unsized until assigned. Preserve the
  // one-sided problem by supplying an explicit lower array of minus infinity.
  if (!bounded) l.setConstant(-std::numeric_limits<double>::infinity());
  qp.init(HH, g, nullopt, nullopt, CC, l, u, ruiz);
#else
  if (bounded) qp.init(HH, g, nullopt, nullopt, CC, l, u, ruiz);
  else qp.init(HH, g, nullopt, nullopt, CC, nullopt, u, ruiz);
#endif
  qp.solve();
  const auto& info = qp.results.info;
  std::cout << "{\"kind\":\"result\",\"version\":\"" << PROXSUITE_VERSION
            << "\",\"backend\":\"" << (AUDIT_SPARSE ? "sparse" : "dense")
            << "\",\"mode\":\"" << (audit::signed_support ? "signed" : (AUDIT_TRACE ? "trace" : "clean"))
            << "\",\"status\":\"" << status_name(info.status)
            << "\",\"status_id\":" << static_cast<int>(info.status)
            << ",\"iterations\":" << info.iter << ",\"outer_iterations\":" << info.iter_ext
            << ",\"tests_logged\":" << audit::count
            << ",\"eps_primal_inf_default\":" << shipped_eps
            << ",\"eps_primal_inf\":" << qp.settings.eps_primal_inf
            << ",\"eps_abs\":" << qp.settings.eps_abs << ",\"eps_rel\":" << qp.settings.eps_rel
            << ",\"max_iter\":" << qp.settings.max_iter
            << ",\"max_iter_in\":" << qp.settings.max_iter_in
            << ",\"frequency\":" << qp.settings.frequence_infeasibility_check
            << ",\"ruiz\":" << ruiz << ",\"finite_lower\":" << bounded
            << ",\"lower_api\":\"" << (bounded ? "finite" : (AUDIT_SPARSE ? "negative_infinity" : "omitted"))
            << "\"";
  audit::array("x", qp.results.x);
  audit::array("z", qp.results.z);
  std::cout << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
