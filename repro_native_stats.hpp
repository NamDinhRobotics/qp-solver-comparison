#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <ostream>
#include <stdexcept>
#include <string>
struct Attempt {
    double ms;
    bool ok;
    double violation;
    double objective;
    int solver_status = -1;
    int primal_status = -1;
    std::string error;
    // A negative index denotes an unperturbed solve. Only a valid pair has
    // both differences, recorded on the hot-start leg at this same index.
    int linear_term_index = -1;
    double rel_objective_difference = std::numeric_limits<double>::quiet_NaN();
    double primal_linf_difference = std::numeric_limits<double>::quiet_NaN();
};
inline double missing() { return std::numeric_limits<double>::quiet_NaN(); }
inline double median(std::vector<double> v) {
    if(v.empty()) return missing();
    std::sort(v.begin(),v.end()); const size_t n=v.size();
    return n%2?v[n/2]:0.5*v[n/2-1]+0.5*v[n/2];
}
// Equivalent to Python round(p*(n-1)), independent of the process rounding mode.
inline size_t percentile_index(double p,size_t n) {
    if(!n) throw std::invalid_argument("empty percentile");
    const double x=p*(n-1),lo=std::floor(x),fraction=x-lo;
    const size_t k=static_cast<size_t>(lo);
    return std::min(n-1,k+size_t(fraction>.5 || (fraction==.5 && k%2)));
}
struct Stat {
    double median=missing(),p95=missing(),p99=missing(),min_=missing(),viol=missing(),obj=missing();
    double success_median=missing(),failed_median=missing();
    int ok=0,expected=0,warmup_failed=0;
    std::vector<Attempt> attempts,warmup,initialization;
    bool complete() const { return expected>0 && ok==expected && warmup_failed==0 && int(attempts.size())==expected; }
};
inline Stat summarise(std::vector<Attempt> a,int reps,int warmup_failed=0) {
    Stat s; s.expected=reps; s.warmup_failed=warmup_failed;
    std::vector<double> good,bad;
    for(auto& r:a) {
        r.ok=r.ok && std::isfinite(r.ms) && r.ms>=0 && std::isfinite(r.violation) && std::isfinite(r.objective);
        if(r.ok) {
            ++s.ok;good.push_back(r.ms);s.viol=std::isfinite(s.viol)?std::max(s.viol,r.violation):r.violation;s.obj=r.objective;
        } else if(std::isfinite(r.ms)) bad.push_back(r.ms);
    }
    s.attempts=std::move(a);
    s.success_median=median(good);s.failed_median=median(bad);
    if(s.complete()) { std::sort(good.begin(),good.end());s.median=median(good);s.min_=good.front();s.p95=good[percentile_index(.95,good.size())];s.p99=good[percentile_index(.99,good.size())]; }
    return s;
}
inline Stat summarise_runs(std::vector<Attempt> a,std::vector<Attempt> warm,int reps,std::vector<Attempt> init={}) {
    int failed=0;
    for(const auto& x:warm)failed+=!x.ok;
    for(const auto& x:init)failed+=!x.ok;
    Stat s=summarise(std::move(a),reps,failed);
    s.warmup=std::move(warm);s.initialization=std::move(init);return s;
}
inline void number(std::ostream& o,double x){ if(std::isfinite(x)) o<<x;else o<<"null"; }
inline void quoted(std::ostream& o,const std::string& value) {
    static const char hex[]="0123456789abcdef";
    o<<'"';
    for(unsigned char c:value) {
        if(c=='"' || c=='\\')o<<'\\'<<char(c);
        else if(c<0x20)o<<"\\u00"<<hex[c>>4]<<hex[c&15];
        else o<<char(c);
    }
    o<<'"';
}
