// Thin ABI over the *same* three cold implementations as revision/native.
#include "../native/hot.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <type_traits>

static_assert(std::is_same_v<qpOASES::real_t, double>);
static_assert(sizeof(qpOASES::int_t) == sizeof(int));
static_assert(native::qpmad_cold == 2 && native::eiquadprog_cold == 3 &&
              native::qpOASES_cold == 4 && native::all_mpc == 1023);

// solvers.cpp references this fourth backend. The ABI rejects it before
// dispatch. PIQP remains exclusively the original Python plugin in this sweep.
namespace native {
Result piqp_dense(const Dense&) {
    throw std::invalid_argument("PIQP outside the three-method bridge");
}
}

#define RICO_API extern "C" __attribute__((visibility("default")))
RICO_API int rico_roster_abi() noexcept { return 1; }

// Used by the build verifier, never entered by a measured call.
RICO_API int rico_roster_options() noexcept {
    try {
        native::print_options();
        std::cout.flush();
        return std::cout.good() ? 0 : 1;
    } catch (...) { return 2; }
}

// P(n,n) and G(m,n) are row-major. Caller owns all arrays. Report slots
// are native return, primal extraction, nWSR, and option mask, respectively.
// Return 0 for an extracted finite solution, 1 for solver failure, negative
// for invalid input, nonfinite output or an exception caught at the ABI.
RICO_API int rico_roster_solve(int method, int n, int m, const double* P,
                              const double* q, const double* G, const double* h,
                              double* x, int* report, char* error, size_t capacity) noexcept {
    if (!report || !error || !capacity) return -1;
    std::fill_n(report, 4, -1);
    error[0] = '\0';
    const auto fail = [&](int code, const char* text) {
        std::snprintf(error, capacity, "%s", text);
        return code;
    };
    try {
        using namespace native;
        if (method < qpmad_cold || method > qpOASES_cold ||
            n < 1 || m < 1 || !P || !q || !G || !h || !x)
            return fail(-1, "invalid method, size or pointer");
        Dense p;
        p.P = Eigen::Map<const Row>(P, n, n);
        p.q = Eigen::Map<const V>(q, n);
        p.G = Eigen::Map<const Row>(G, m, n);
        p.h = Eigen::Map<const V>(h, m);
        p.A.resize(0, n);
        p.b.resize(0);
        if (!p.P.allFinite() || !p.q.allFinite() || !p.G.allFinite() || !p.h.allFinite())
            return fail(-2, "nonfinite input");
        auto r = solve_dense(static_cast<Method>(method), p, all_mpc);
        report[0] = r.code;
        report[1] = r.primal_code;
        report[2] = r.iterations;
        report[3] = r.mask;
        if (!r.ok) return 1;
        if (r.x.size() != n || !r.x.allFinite()) return fail(-3, "invalid primal");
        std::copy_n(r.x.data(), n, x);
        return 0;
    } catch (const std::exception& e) {
        return fail(-4, e.what());
    } catch (...) {
        return fail(-5, "nonstandard native exception");
    }
}
