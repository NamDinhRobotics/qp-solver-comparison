#include <Eigen/Dense>
#include <iomanip>
#include <iostream>
#include <qpmad/solver.h>
#include <eiquadprog/eiquadprog-fast.hpp>
#include "hot.hpp"

namespace native {
// Binary factors relative to the two *actual* library presets, not a copy
// of their numeric values. In double precision enableFarBounds is unchanged.
#define OPTION_FIELDS(X) \
    X(0,enableRamping) X(1,enableFlippingBounds) X(2,enableRegularisation) \
    X(3,enableNZCTests) X(4,enableDriftCorrection) X(5,enableEqualities) \
    X(6,terminationTolerance) X(7,initialStatusBounds) \
    X(8,numRegularisationSteps) X(9,numRefinementSteps)

static qpOASES::Options options(int mask) {
    qpOASES::Options opt;
    opt.setToDefault();
    qpOASES::Options m;
    m.setToMPC();
    require(mask >= 0 && mask <= all_mpc, "invalid option mask");
#define APPLY(i,field) if(mask & (1<<i)) opt.field = m.field;
    OPTION_FIELDS(APPLY)
#undef APPLY
    opt.printLevel = qpOASES::PL_NONE;
    return opt;
}

static int active_mask(const qpOASES::Options& o) {
    const auto d=options(0), m=options(all_mpc);
    int mask=0;
#define OBSERVE(i,field) \
    require(d.field!=m.field, "preset levels identical for " #field); \
    if(o.field==m.field) mask |= (1<<i); \
    else require(o.field==d.field, "unexpected effective value for " #field);
    OPTION_FIELDS(OBSERVE)
#undef OBSERVE
    return mask;
}

void print_options() {
    qpOASES::Options d,m;
    d.setToDefault();
    m.setToMPC();
    require(d.enableFarBounds==m.enableFarBounds, "far bounds differ");
    std::cout << std::setprecision(17);
#define SHOW(i,field) std::cout << i << " " #field " " << double(d.field) << " " << double(m.field) << "\n";
    OPTION_FIELDS(SHOW)
#undef SHOW
    require(active_mask(m)==all_mpc && active_mask(d)==0, "preset mismatch");
}

HotChain::HotChain(const Dense& p, int levels)
    : H(p.P), G(p.G), lo(V::Constant(p.h.size(),-qpOASES::INFTY)),
      hi(p.h), qp(p.q.size(),p.h.size()), mask(levels) {
    require(!p.A.rows(),"QP preset study requires condensed MPC");
    require(qp.setOptions(options(mask))==qpOASES::SUCCESSFUL_RETURN,"option setup failed");
    require(active_mask(qp.getOptions())==mask,"setOptions changed requested mask");
}

Result HotChain::step(const V& q, bool initialize) {
    using namespace qpOASES;
    Result r;
    r.x.resize(q.size());
    int_t nWSR=10000;
    const auto t = Clock::now();
    const auto rv = initialize ?
        qp.init(H.data(),q.data(),G.data(),nullptr,nullptr,lo.data(),hi.data(),nWSR) :
        qp.hotstart(q.data(),nullptr,nullptr,lo.data(),hi.data(),nWSR);
    r.api=duration(t);
    r.code=int(rv);
    r.iterations=int(nWSR);
    r.mask=mask;
    if(rv==SUCCESSFUL_RETURN) r.primal_code=int(qp.getPrimalSolution(r.x.data()));
    r.ok = rv==SUCCESSFUL_RETURN && r.primal_code==SUCCESSFUL_RETURN;
    return r;
}

V HotChain::multipliers(int& code) const {
    V y=V::Constant(H.rows()+G.rows(),missing);
    code=int(qp.getDualSolution(y.data()));
    return y;
}

Result solve_dense(Method method,const Dense& p,int mask) {
    if(method==PIQP_dense) return piqp_dense(p);
    if(method==qpOASES_cold) {
        HotChain chain(p,mask);
        return chain.step(p.q,true);
    }
    Result r;
    const int n=p.q.size(), e=p.A.rows(), m=p.G.rows();
    M H=p.P;
    V g=p.q;
    if(method==qpmad_cold) {
        M A(m+e,n);
        A.topRows(e)=p.A;
        A.bottomRows(m)=p.G;
        V lo(m+e),hi(m+e);
        lo.head(e)=p.b; hi.head(e)=p.b;
        lo.tail(m).setConstant(-std::numeric_limits<double>::infinity());
        hi.tail(m)=p.h;
        qpmad::Solver solver;
        const auto t=Clock::now();
        auto rv=solver.solve(r.x,H,g,A,lo,hi);
        r.api=duration(t);
        r.code=int(rv);
        r.ok=rv==qpmad::Solver::OK;
    } else if(method==eiquadprog_cold) {
        using namespace eiquadprog::solvers;
        M A=p.A, C=-p.G;
        V b=-p.b,h=p.h;
        r.x.resize(n);
        EiquadprogFast solver;
        solver.reset(n,e,m);
        const auto t=Clock::now();
        auto rv=solver.solve_quadprog(H,g,A,b,C,h,r.x);
        r.api=duration(t);
        r.code=int(rv);
        r.ok=rv==EIQUADPROG_FAST_OPTIMAL;
    } else throw std::invalid_argument("unknown dense method");
    return r;
}
}
