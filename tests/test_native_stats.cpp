#include "../repro_native_stats.hpp"
#include <cassert>
#include <sstream>
int main(){
    auto s=summarise({{1,true,0,-2,-1,-1,{}},{3,true,0,-2,-1,-1,{}}},2);
    assert(s.complete()&&s.median==2&&s.ok==2);
    auto m=summarise({{.01,false,missing(),missing(),-1,-1,{}},{10,true,0,-2,-1,-1,{}}},2);
    assert(!m.complete()&&m.ok==1&&std::isnan(m.median)&&m.success_median==10&&m.failed_median==.01);
    auto b=summarise({{1,true,0,missing(),-1,-1,{}}},1);assert(!b.complete()&&b.ok==0);
    auto w=summarise({{1,true,0,-2,-1,-1,{}}},1,1);assert(!w.complete());
    std::ostringstream o;number(o,missing());assert(o.str()=="null");
}
