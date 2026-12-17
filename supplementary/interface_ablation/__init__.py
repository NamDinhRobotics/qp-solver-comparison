"""Interface timing study on a single OSQP binary."""
OPTIONS = dict(verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=100000,
               check_termination=25, warm_starting=False, polishing=True,
               adaptive_rho=1, adaptive_rho_interval=50)
CASES = ('wbc_id',) + tuple('srbd_mpc_condensed_N%d' % n for n in (10, 20, 30, 40))
PATHS = ('cpp_fresh', 'python_fresh', 'qpsolvers_csc', 'qpsolvers_dense',
         'cpp_persistent', 'python_persistent')
REPEATS = 20
WARMUPS = 3
