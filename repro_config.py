"""Shared prospective roster; these are solver names, not historical locks."""
EXPECTED_SOLVERS = ('clarabel', 'cvxopt', 'daqp', 'ecos', 'highs', 'osqp',
                    'piqp', 'proxqp', 'qpalm', 'quadprog', 'scs')
NATIVE_SOLVERS = ('qpmad', 'eiquadprog', 'qpOASES')
NATIVE_CONFIGURATIONS = ('qpmad', 'eiquadprog', 'qpOASES', 'qpOASES_hotstart',
                         'qpOASES_mpc', 'qpOASES_mpc_hotstart')
DISTRIBUTIONS = {'highs':'highspy', 'proxqp':'proxsuite', 'pinocchio':'pin'}
