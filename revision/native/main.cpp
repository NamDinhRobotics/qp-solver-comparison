// Native timing harness. The orchestrator sends immutable problem data and an
// explicit execution order via stdin. A separate descriptor receives results,
// so solver diagnostics can never be mistaken for measurements.
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include "forms.hpp"
#include "hot.hpp"

namespace native {
template<typename T>
void read(T* ptr, std::size_t n) {
    if(n) require(std::fread(ptr,sizeof(T),n,stdin)==n,"truncated input");
}
M matrix(int m,int n) {
    M x(m,n); read(x.data(),x.size());
    require(x.allFinite(),"nonfinite input matrix");
    return x;
}
V vector(int m) {
    V v(m); read(v.data(),v.size());
    require(v.allFinite(),"nonfinite input vector");
    return v;
}
Dense dense(int n,int eq,int in) {
    return {matrix(n,n),matrix(eq,n),matrix(in,n),vector(n),vector(eq),vector(in)};
}
Sparse sparse(int n,int eq,int in) {
    const auto d=dense(n,eq,in);
    return {d.P.sparseView(),d.A.sparseView(),d.G.sparseView(),d.q,d.b,d.h};
}

struct Plan {
    int method,mode,mask,index;
};
static_assert(sizeof(Plan)==4*sizeof(int));
struct Writer {
    FILE* file;
    V pad;
    explicit Writer(int fd,int width):file(fdopen(fd,"wb")),pad(V::Constant(width,missing)) {
        require(file!=nullptr,"invalid result descriptor");
    }
    template<class T>
    void send(const T* p,int n) {
        require(std::fwrite(p,sizeof(T),n,file)==std::size_t(n),"result write failure");
    }
    void record(const Plan& task,const Result& r,ns total,ns build) {
        const int hdr[10]={task.method,task.mode,task.mask,task.index,r.code,r.primal_code,
                           r.iterations,r.mask,r.dual_code,r.ok?1:0};
        const ns times[3]={total,build,r.api};
        send(hdr,10); send(times,3);
        require(r.x.size()<=pad.size(),"unexpected output size");
        if(r.ok) {
            send(r.x.data(),r.x.size());
            send(pad.data(),pad.size()-r.x.size());
        } else send(pad.data(),pad.size());
        if(task.mode==changed_tail) send(r.dual.data(),r.dual.size());
    }
    void close() {require(std::fclose(file)==0,"result close failure");}
};

// Optional pacing belongs outside BOTH clocks. Store relative intervals
// rather than wall-clock timestamps. No catch-up bursts after overruns.
struct Pacer {
    FILE* file;
    bool use_recovery;
    Clock::time_point previous{};
    ns last=0;
    bool first=true;
    explicit Pacer(int fd, bool recovery):file(fd<0?nullptr:fdopen(fd,"wb")),use_recovery(recovery) {
        require(fd<0 || file!=nullptr,"invalid schedule descriptor");
    }
    void before(Mode mode, bool wbc, int index) {
        if(!file) return;
        const bool tail=mode==fixed_tail||mode==changed_tail;
        const ns period=wbc ? 1000000LL:30000000LL;
        const ns calm=last+std::max<ns>(last,2000000LL);
        ns target=first ? 0:(tail?(use_recovery?std::max(period,2*last):period):calm);
        // Keep one continuous solver state, but cool between 100-call MPC
        // blocks. Impose the pause even after an overrun, outside all timers.
        if(!first && tail && !wbc && index>0 && index%100==0)
            target=std::max(target,last)+750000000LL;
        const auto a=Clock::now();
        if(!first) std::this_thread::sleep_until(previous+std::chrono::nanoseconds(target));
        const auto t=Clock::now();
        const ns interval=first?0:std::chrono::duration_cast<std::chrono::nanoseconds>(t-previous).count();
        const ns wait=std::chrono::duration_cast<std::chrono::nanoseconds>(t-a).count();
        const ns timing[3]={target,interval,wait};
        require(std::fwrite(timing,sizeof(ns),3,file)==3,"cannot record cadence");
        require(interval>=target,"early wake");
        previous=t;
        first=false;
    }
    void close() { if(file) require(std::fclose(file)==0,"schedule close failure"); }
};

void run(int fd,int pace_fd, bool recovery) {
    int header[3]; read(header,3);
    int n=header[0], rows=header[1], hot=header[2];
    require(n>=0 && n<=40 && rows>0 && rows<=100000 && (hot==0||hot==1),"bad dimensions");
    Writer out(fd,n?25*n:30);
    Pacer pacer(pace_fd,recovery);
    std::vector<Plan> plans(rows); read(plans.data(),plans.size());
    Dense fixedD;
    Sparse fixedS;
    Model model{n};
    std::unique_ptr<Elimination> dense_cache;
    std::unique_ptr<Stages> sparse_cache;
    if(n==0) fixedD=dense(30,18,48);
    else {
        fixedD=dense(12*n,0,24*n);
        fixedS=sparse(25*n,13*n,24*n);
        model={n,matrix(13,13),matrix(13,12),matrix(24,12),vector(13),vector(12),
               vector(24),vector(13),vector(13*n)};
        dense_cache=std::make_unique<Elimination>(model);
        sparse_cache=std::make_unique<Stages>(model);
        equal_forms(dense_cache->problem,fixedD);
        equal_forms(sparse_cache->problem,fixedS);
    }
    M changing;
    if(hot) changing=matrix(12*n,rows);
    require(std::fgetc(stdin)==EOF,"trailing input");

    std::unique_ptr<HotChain> chain;
    if(hot) chain=std::make_unique<HotChain>(fixedD,all_mpc);
    bool valid_chain=true;
    for(int j=0;j<rows;++j) {
        const Plan task=plans[j];
        const Method method=static_cast<Method>(task.method);
        const Mode mode=static_cast<Mode>(task.mode);
        require((method==qpOASES_hot)==bool(hot) && (mode==changed_tail)==bool(hot),
                "hot and cold tasks must be distinct");
        const bool is_sparse=method==PIQP_sparse || method==qpSWIFT_sparse;
        const int width=is_sparse ? fixedS.q.size():fixedD.q.size();
        Result result;
        ns total=-1, build=0;
        pacer.before(mode,n==0,task.index);
        if(hot) {
            if(valid_chain) {
                const V g=changing.col(j);
                const auto t=Clock::now();
                result=chain->step(g,j==0);
                total=duration(t);
                valid_chain=result.ok && result.x.allFinite();
            } else result.code=-998; // chain failed earlier, no attempt
            if(valid_chain) result.dual=chain->multipliers(result.dual_code);
            else result.dual=V::Constant(36*n,missing);
        } else {
            const auto t=Clock::now();
            try {
                if(is_sparse) {
                    const Sparse* p=&fixedS;
                    std::unique_ptr<Stages> fresh;
                    if(mode==rebuild) {
                        fresh=std::make_unique<Stages>(model);
                        p=&fresh->problem;
                    } else if(mode==cached) {
                        sparse_cache->update(model); p=&sparse_cache->problem;
                    }
                    if(mode==rebuild||mode==cached) build=duration(t);
                    result=(method==PIQP_sparse ? piqp_sparse(*p) : swift_sparse(*p));
                    total=duration(t);
                } else {
                    const Dense* p=&fixedD;
                    std::unique_ptr<Elimination> fresh;
                    if(mode==rebuild) {
                        fresh=std::make_unique<Elimination>(model);
                        p=&fresh->problem;
                    } else if(mode==cached) {
                        dense_cache->update(model); p=&dense_cache->problem;
                    }
                    if(mode==rebuild||mode==cached) build=duration(t);
                    result=solve_dense(method,*p,task.mask);
                    total=duration(t);
                }
            } catch(const std::exception& e) {
                total=duration(t);
                std::cerr<<"exception at row "<<j<<": "<<e.what()<<'\n';
            }
        }
        result.ok=result.ok && result.x.size()==width && result.x.allFinite();
        out.record(task,result,total,build);
        pacer.last=std::max<ns>(total,0);
    }
    if(n) {
        // An accidental input mutation invalidates the whole paired case.
        equal_forms(dense_cache->problem,fixedD);
        equal_forms(sparse_cache->problem,fixedS);
    }
    out.close();
    pacer.close();
}
}

int main(int argc,char** argv) {
    try {
        native::require(argc==2 || argc==4,"usage: rico-native --options | <results-fd> [<pace-fd> periodic|recovery]");
        if(std::string(argv[1])=="--options") native::print_options();
        else {
            const std::string mode=argc==4?argv[3]:"continuous";
            native::require(mode=="continuous" || mode=="periodic" || mode=="recovery","invalid pace");
            native::run(std::stoi(argv[1]),argc==4?std::stoi(argv[2]):-1,mode=="recovery");
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
