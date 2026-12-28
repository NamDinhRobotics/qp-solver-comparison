// One cold solve per process. No stopwatch, time limit or repeated benchmark.
#include <qpOASES.hpp>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::vector<double>;
constexpr int all_mpc=1023;
void require(bool ok,const char* what) { if (!ok) throw std::runtime_error(what); }
#include "presets.hpp"  // extracted from the pinned native adapter at build time

Vec read_vector(int n) {
    Vec v(n);
    require(bool(std::cin.read(reinterpret_cast<char*>(v.data()),n*sizeof(double))),"input truncated");
    return v;
}
void dump(const char* name,const Vec& v) {
    std::cout << name;
    for (double x:v) std::cout << ' ' << x;
    std::cout << '\n';
}
Vec prior;
int ramps=0;
}

namespace qpOASES {
Vec working(QProblem& qp) {
    Vec v(qp.getNV()+qp.getNC());
    require(qp.getWorkingSet(v.data())==SUCCESSFUL_RETURN,"getWorkingSet");
    const auto split=v.begin()+qp.getNV();
    const auto active=[](double x){ return x!=0; };
    require(std::count_if(v.begin(),split,active)==qp.getNFX(),"nFX mismatch");
    require(std::count_if(split,v.end(),active)==qp.getNAC(),"nAC mismatch");
    return v;
}
void aux_ramp() { ++ramps; }
void aux_snapshot(QProblem& qp, Bounds& bounds,const real_t* dual,const real_t* upper,int after) {
    int n=qp.getNV(), m=qp.getNC(), bounded=0;
    for (int i=0;i<n;++i) bounded+=bounds.getType(i)==ST_BOUNDED;
    prior=working(qp);
    std::cout << (after?"after ":"before ") << qp.getNFX() << ' ' << qp.getNAC()
              << ' ' << bounded << ' ' << ramps
              << ' ' << *std::min_element(dual,dual+n) << ' ' << *std::max_element(dual,dual+n)
              << ' ' << *std::min_element(upper,upper+m) << ' ' << *std::max_element(upper,upper+m) << '\n';
    dump("state",prior);
}
void aux_check(QProblem& qp) {
    require(working(qp)==prior,"working set changed outside changeActiveSet");
}
void aux_change(QProblem& qp,int iter,int index,bool bound,int side,bool zero) {
    auto now=working(qp);
    std::cout << "step " << iter << ' ' << index << ' ' << bound << ' '
              << (side==ST_UNDEFINED ? 2 : side) << ' ' << zero;
    for (std::size_t i=0;i<prior.size();++i)
        if (now[i]!=prior[i]) std::cout << ' ' << i << ' ' << prior[i] << ' ' << now[i];
    std::cout << '\n';
    prior.swap(now);
}
}

int main(int argc,char** argv) try {
    using namespace qpOASES;
    require(argc==3,"expected horizon and mask");
    const int N=std::stoi(argv[1]), mask=std::stoi(argv[2]);
    require((N==10 || N==40) && mask>=0 && mask<=1023 &&
            ((mask&894)==0 || (mask&894)==894),"outside diagnostic design");
    const int n=12*N, m=24*N;
    Vec H=read_vector(n*n), g=read_vector(n), G=read_vector(m*n), h=read_vector(m);
    require(std::cin.peek()==EOF,"trailing input");
    Vec lo(m,-INFTY), x(n), y(n+m);
    QProblem qp(n,m);
    require(qp.setOptions(options(mask))==SUCCESSFUL_RETURN,"setOptions");
    const auto o=qp.getOptions();
    require(active_mask(o)==mask,"effective mask mismatch");
    std::cout << std::setprecision(17) << "options " << N << ' ' << mask << ' '
              << int(o.enableFarBounds) << ' ' << int(o.enableRamping) << ' '
              << int(o.initialStatusBounds) << '\n';
    int_t steps=10000;
    const auto rc=qp.init(H.data(),g.data(),G.data(),nullptr,nullptr,lo.data(),h.data(),steps);
    require(rc==SUCCESSFUL_RETURN,"qp.init");
    aux_check(qp);
    const auto primal=qp.getPrimalSolution(x.data()), dual=qp.getDualSolution(y.data());
    require(primal==SUCCESSFUL_RETURN && dual==SUCCESSFUL_RETURN,"solution unavailable");
    std::cout << "result " << int(rc) << ' ' << int(primal) << ' ' << int(dual)
              << ' ' << steps << ' ' << qp.getNFX() << ' ' << qp.getNAC() << ' ' << ramps << '\n';
    dump("final",prior);
    dump("x",x);
    dump("y",y);
    return std::cout ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
