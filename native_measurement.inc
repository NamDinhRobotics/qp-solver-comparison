// Included by cpp_bench.cpp after Problem and solver API declarations.
#include "repro_native_stats.hpp"
#include <cstdlib>
static int native_warmup() {
    const char* value=std::getenv("QPBENCH_NATIVE_WARMUP");
    if(!value)return 3;
    size_t end=0;int n=std::stoi(value,&end);
    if(end!=std::string(value).size() || n<0 || n>100000)throw std::invalid_argument("invalid QPBENCH_NATIVE_WARMUP");
    return n;
}
static double violation(const Problem& p,const VectorXd& x) {
    double v=0.;
    if(p.n_in)v=std::max(0.,(p.G*x-p.h).maxCoeff())/std::max(1.,p.h.cwiseAbs().maxCoeff());
    if(p.n_eq)v=std::max(v,(p.A*x-p.b).cwiseAbs().maxCoeff()/std::max(1.,p.b.cwiseAbs().maxCoeff()));
    return v;
}
static Attempt checked(const Problem& p,const VectorXd& q,const VectorXd& x,bool success,double ms,int status,int primal=-1) {
    Attempt a{ms,false,missing(),missing(),status,primal,{}};
    if(!success){a.error="backend did not report success";return a;}
    if(x.size()!=p.n || !x.allFinite()){a.error="invalid primal shape or nonfinite primal";return a;}
    a.violation=violation(p,x);a.objective=0.5*x.dot(p.P*x)+q.dot(x);
    a.ok=std::isfinite(ms)&&ms>=0&&std::isfinite(a.violation)&&std::isfinite(a.objective);
    if(!a.ok)a.error="invalid timing, objective or residual";
    return a;
}
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void append_attempt(std::vector<Attempt>& a,std::vector<Attempt>& warm,int r,int warmups,const Attempt& value){
    (r<warmups?warm:a).push_back(value);
}
static Stat run_qpmad(const Problem& p,int reps) {
    const int m=p.n_eq+p.n_in,warmups=native_warmup();
    MatrixXd A(m,p.n);VectorXd lb(m),ub(m);
    if(p.n_eq){A.topRows(p.n_eq)=p.A;lb.head(p.n_eq)=p.b;ub.head(p.n_eq)=p.b;}
    A.bottomRows(p.n_in)=p.G;lb.tail(p.n_in).setConstant(-std::numeric_limits<double>::infinity());ub.tail(p.n_in)=p.h;
    std::vector<Attempt> a,warm;
    for(int r=0;r<reps+warmups;++r){
        MatrixXd H=p.P;VectorXd g=p.q,x; qpmad::Solver solver;
        auto t=Clock::now();double ms=0;int status=-1;std::string error;
        try{status=int(solver.solve(x,H,g,A,lb,ub));ms=elapsed(t);}
        catch(const std::exception& e){ms=elapsed(t);error=e.what();}
        auto v=checked(p,p.q,x,error.empty()&&status==qpmad::Solver::OK,ms,status);
        if(!error.empty())v.error=error;
        append_attempt(a,warm,r,warmups,v);
    }
    return summarise_runs(a,warm,reps);
}
static Stat run_eiquadprog(const Problem& p,int reps){
    const int warmups=native_warmup();
    MatrixXd Aeq=p.n_eq?p.A:MatrixXd(0,p.n);VectorXd beq=p.n_eq?VectorXd(-p.b):VectorXd(0);
    MatrixXd Cin=-p.G;VectorXd din=p.h;std::vector<Attempt>a,warm;
    for(int r=0;r<reps+warmups;++r){
        eiquadprog::solvers::EiquadprogFast qp;qp.reset(p.n,Aeq.rows(),Cin.rows());
        MatrixXd Q=p.P;VectorXd c=p.q,x=VectorXd::Constant(p.n,missing());
        auto t=Clock::now();double ms=0;int status=-1;std::string error;
        try{status=int(qp.solve_quadprog(Q,c,Aeq,beq,Cin,din,x));ms=elapsed(t);}
        catch(const std::exception& e){ms=elapsed(t);error=e.what();}
        auto v=checked(p,p.q,x,error.empty()&&status==eiquadprog::solvers::EIQUADPROG_FAST_OPTIMAL,ms,status);
        if(!error.empty())v.error=error;
        append_attempt(a,warm,r,warmups,v);
    }
    return summarise_runs(a,warm,reps);
}
struct QpoasesResults {
    Stat cold, hot, paired_reset;
};

static QpoasesResults run_qpoases(const Problem& p, int reps, bool mpc_preset) {
    using namespace qpOASES;
    using RowMatrix = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    const int m = p.n_eq + p.n_in, warmups = native_warmup();
    RowMatrix Ar(m,p.n);
    if (p.n_eq) Ar.topRows(p.n_eq) = p.A;
    Ar.bottomRows(p.n_in) = p.G;
    VectorXd lb(m), ub(m);
    if (p.n_eq) { lb.head(p.n_eq) = p.b; ub.head(p.n_eq) = p.b; }
    lb.tail(p.n_in).setConstant(-INFTY);
    ub.tail(p.n_in) = p.h;
    Options opt;
    if (mpc_preset) opt.setToMPC();
    opt.printLevel = PL_NONE;

    // Only the native init or hotstart call is timed. Allocation, conversion,
    // options, primal retrieval, and numerical checks lie outside both clocks.
    auto solve = [&](QProblem& qp, const VectorXd& g, VectorXd& x, RowMatrix* H) {
        x.setConstant(p.n, missing());
        int_t nWSR = 10000;
        auto t = Clock::now();
        const auto rv = H ? qp.init(H->data(), g.data(), Ar.data(), nullptr, nullptr,
                                    lb.data(), ub.data(), nWSR)
                          : qp.hotstart(g.data(), nullptr, nullptr, lb.data(), ub.data(), nWSR);
        const double ms = elapsed(t);
        const int primal = rv == SUCCESSFUL_RETURN ? int(qp.getPrimalSolution(x.data())) : -1;
        return checked(p, g, x, rv == SUCCESSFUL_RETURN && primal == SUCCESSFUL_RETURN,
                       ms, int(rv), primal);
    };
    auto fresh = [&](const VectorXd& g, VectorXd& x) {
        // qpOASES can regularize the Hessian in place. Never share its
        // backing storage between a fresh solve and the persistent chain.
        RowMatrix H = p.P;
        QProblem qp(p.n,m);
        qp.setOptions(opt);
        return solve(qp, g, x, &H);
    };

    // Keep the fixed-q cold benchmark separate from the changing-g control.
    std::vector<Attempt> a, warm;
    VectorXd reset_x, hot_x;
    for (int r = 0; r < reps + warmups; ++r)
        append_attempt(a, warm, r, warmups, fresh(p.q, reset_x));

    RowMatrix hot_H = p.P;
    QProblem qp(p.n,m);
    qp.setOptions(opt);
    const Attempt init = solve(qp, p.q, hot_x, &hot_H);
    bool active = init.ok;
    std::vector<Attempt> a_hot, warm_hot, a_reset, warm_reset;
    VectorXd g(p.n);
    for (int r = 0; r < reps + warmups; ++r) {
        for (int i = 0; i < p.n; ++i)
            g[i] = p.q[i] * (1. + 1e-3 * std::sin(.1*r + i));
        // Alternate first position while retaining the hot chain's order.
        // Independent reset calls remain observable if the chain fails.
        Attempt h{};
        if (active && r % 2 == 0) h = solve(qp, g, hot_x, nullptr);
        Attempt reset = fresh(g, reset_x);
        if (active && r % 2 == 1) h = solve(qp, g, hot_x, nullptr);
        reset.linear_term_index = r;
        append_attempt(a_reset, warm_reset, r, warmups, reset);
        if (!active) continue;
        h.linear_term_index = r;
        if (h.ok && reset.ok) {
            h.rel_objective_difference = std::abs(h.objective - reset.objective) /
                                         std::max(1., std::abs(reset.objective));
            h.primal_linf_difference = (hot_x - reset_x).cwiseAbs().maxCoeff();
        }
        append_attempt(a_hot, warm_hot, r, warmups, h);
        active = h.ok; // never propagate an invalid hot state
    }
    return {summarise_runs(std::move(a), std::move(warm), reps),
            summarise_runs(std::move(a_hot), std::move(warm_hot), reps, {init}),
            summarise_runs(std::move(a_reset), std::move(warm_reset), reps)};
}
static void emit_attempts(const std::vector<Attempt>& rows){
    std::cout<<"[";bool first=true;
    for(const auto& a:rows){
        if(!first)std::cout<<",";first=false;
        std::cout<<"{\"ms\":";number(std::cout,a.ms);
        std::cout<<",\"ok\":"<<(a.ok?"true":"false")<<",\"status\":";quoted(std::cout,a.ok?"ok":"failed");
        std::cout<<",\"solver_status\":"<<a.solver_status<<",\"primal_status\":"<<a.primal_status;
        std::cout<<",\"rel_violation\":";number(std::cout,a.violation);
        std::cout<<",\"objective\":";number(std::cout,a.objective);
        if(a.linear_term_index >= 0) {
            std::cout<<",\"linear_term_index\":"<<a.linear_term_index;
            if(std::isfinite(a.rel_objective_difference) && std::isfinite(a.primal_linf_difference)) {
                std::cout<<",\"rel_objective_difference\":";number(std::cout,a.rel_objective_difference);
                std::cout<<",\"primal_linf_difference\":";number(std::cout,a.primal_linf_difference);
            }
        }
        if(!a.error.empty()){std::cout<<",\"error\":";quoted(std::cout,a.error);}
        std::cout<<"}";
    }
    std::cout<<"]";
}
static void emit(const std::string& inst,const std::string& solver,const Stat& s,bool& first,const Stat* reset=nullptr){
    if(!first)std::cout<<",\n";first=false;
    std::cout<<"  {\"schema\":3,\"instance\":";quoted(std::cout,inst);
    std::cout<<",\"solver\":";quoted(std::cout,solver);
    std::cout<<",\"median_ms\":";number(std::cout,s.median);
    std::cout<<",\"p95_ms\":";number(std::cout,s.p95);
    std::cout<<",\"p99_ms\":";number(std::cout,s.p99);std::cout<<",\"min_ms\":";number(std::cout,s.min_);
    std::cout<<",\"n_ok\":"<<s.ok<<",\"n_expected\":"<<s.expected<<",\"n_attempted\":"<<s.attempts.size();
    std::cout<<",\"n_failed\":"<<(s.attempts.size()-s.ok)<<",\"n_unattempted\":"<<(s.expected-int(s.attempts.size()));
    std::cout<<",\"warmup_failed\":"<<s.warmup_failed<<",\"status\":";quoted(std::cout,s.complete()?"ok":(s.ok?"partial_failure":"not_found"));
    std::cout<<",\"rel_violation\":";number(std::cout,s.viol);
    std::cout<<",\"quality_scope\":\"maximum residual over successful measured attempts; no shared tolerance implied\"";
    std::cout<<",\"objective\":";number(std::cout,s.obj);
    std::cout<<",\"objective_scope\":\"last successful measured attempt, actual linear term\"";
    std::cout<<",\"success_median_ms\":";number(std::cout,s.success_median);
    std::cout<<",\"failed_median_ms\":";number(std::cout,s.failed_median);
    std::cout<<",\"validation_timed\":false,\"percentile_method\":\"nearest index round(p*(n-1)), ties to even\"";
    std::cout<<",\"timing_scope\":\"solver call; constructor and data conversion excluded\",\"attempts\":";
    emit_attempts(s.attempts);std::cout<<",\"warmup\":";emit_attempts(s.warmup);std::cout<<",\"initialization\":";emit_attempts(s.initialization);
    if (reset) {
        int n = 0;
        double objective_max = 0., primal_max = 0.;
        for (const auto& a : s.attempts) {
            if (!a.ok || !std::isfinite(a.rel_objective_difference) ||
                !std::isfinite(a.primal_linf_difference)) continue;
            ++n;
            objective_max = std::max(objective_max, a.rel_objective_difference);
            primal_max = std::max(primal_max, a.primal_linf_difference);
        }
        std::cout << ",\"paired_reset\":";
        bool nested_first = true;
        emit(inst, solver + "_paired_reset", *reset, nested_first);
        std::cout << ",\"pair_quality\":{\"n_paired\":" << n
                  << ",\"complete\":" << (n == s.expected && s.complete() && reset->complete() ? "true" : "false")
                  << ",\"max_rel_objective_difference\":";
        number(std::cout, n ? objective_max : missing());
        std::cout << ",\"max_primal_linf_difference\":";
        number(std::cout, n ? primal_max : missing());
        std::cout << ",\"scope\":\"successful measured pairs, excluding warmups\""
                  << ",\"order\":\"hot first for even linear_term_index, fresh init first for odd\""
                  << ",\"relative_difference\":\"abs(f_hot-f_reset)/max(1,abs(f_reset))\"}";
    }
    std::cout<<"}";
}
