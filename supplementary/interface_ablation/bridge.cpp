// Time the native section only. The Python-to-driver FFI call is outside this scope.
// This bridge links against exactly the same ext_builtin library as Python OSQP.
#include <osqp.h>
#include <algorithm>
#include <chrono>
#include <dlfcn.h>
#include <type_traits>
static_assert(std::is_same_v<OSQPInt, int> && std::is_same_v<OSQPFloat, double>);

extern "C" const char* loaded_library() {
    Dl_info info{};
    return dladdr(reinterpret_cast<void*>(&osqp_solve), &info) ? info.dli_fname : nullptr;
}
extern "C" const char* core_version() { return osqp_version(); }

extern "C" int discard(OSQPSolver* s) { return osqp_cleanup(s); }

// mode 0 = fresh, 1 = construct persistent workspace, 2 = update q and solve
extern "C" int invoke(int timed, int mode, OSQPSolver** workspace, int n, int m,
                      int* pp, int* pi, double* px, int* ap, int* ai, double* ax,
                      double* q, double* l, double* u, double* x, double* y,
                      int* info, double* ms) {
    using Clock = std::chrono::steady_clock;
    auto start = timed ? Clock::now() : Clock::time_point{};
    OSQPSolver* solver = nullptr;
    int rc;
    if (mode == 2) {
        solver = *workspace;
        if (!solver) return -1;
        rc = osqp_update_data_vec(solver, q, nullptr, nullptr);
    } else {
        OSQPCscMatrix P{}, A{};
        OSQPCscMatrix_set_data(&P, n, n, pp[n], px, pi, pp);
        OSQPCscMatrix_set_data(&A, m, n, ap[n], ax, ai, ap);
        OSQPSettings settings{};
        osqp_set_default_settings(&settings);
        settings.verbose = 0;
        settings.eps_abs = settings.eps_rel = 1e-6;
        settings.max_iter = 100000;
        settings.warm_starting = 0;
        settings.polishing = 1;
        settings.check_termination = 25;
        settings.adaptive_rho = 1;
        settings.adaptive_rho_interval = 50;
        rc = osqp_setup(&solver, &P, q, &A, l, u, m, n, &settings);
        if (mode == 1 && !rc) {
            *workspace = solver;
            return 0;
        }
    }
    if (!rc) rc = osqp_solve(solver);
    if (!rc && solver->solution && solver->solution->x && solver->solution->y) {
        std::copy_n(solver->solution->x, n, x);
        std::copy_n(solver->solution->y, m, y);
        info[0] = solver->info->status_val;
        info[1] = solver->info->iter;
        info[2] = solver->info->status_polish;
    } else if (!rc) {
        rc = -2;
    }
    if (mode != 2 && solver) {
        int cleanup = osqp_cleanup(solver);
        if (!rc) rc = cleanup;
    }
    if (timed) *ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    return rc;
}
