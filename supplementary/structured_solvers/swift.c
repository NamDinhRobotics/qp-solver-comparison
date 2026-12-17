/* Thin CSC shim. qpSWIFT borrows the NumPy arrays until QP_CLEANUP. */
#include <qpSWIFT.h>
#include <string.h>
_Static_assert(sizeof(qp_int) == 8, "LP64 required");
_Static_assert(sizeof(qp_real) == 8, "binary64 required");
QP *new_problem(qp_int n, qp_int m, qp_int p, qp_int *pj, qp_int *pi, double *pv,
                qp_int *aj, qp_int *ai, double *av, qp_int *gj, qp_int *gi, double *gv,
                double *q, double *h, double *b) {
    return QP_SETUP(n,m,p,pj,pi,pv,aj,ai,av,gj,gi,gv,q,h,b,0.0,NULL);
}
qp_int solve_problem(QP *qp) { return QP_SOLVE(qp); }
qp_int copy_solution(QP *qp, double *x) {
    memcpy(x, qp->x, sizeof(double)*qp->n);
    qp_int it = qp->stats->IterationCount;
    QP_CLEANUP(qp);
    return it;
}
