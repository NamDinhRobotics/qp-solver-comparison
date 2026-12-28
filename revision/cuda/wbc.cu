// Matched reduced-space WBC projection, on a CPU and a single CUDA block.
// Dense direct small-QP diagnostic. A singular working set is an explicit failure.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
#define HD __host__ __device__
static void check(cudaError_t e,const char* where){
    if(e!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));
}
#define CUDA(x) check(x,#x)
constexpr int n=30,r=12,m=48,capacity=80;
struct Data {
    double M[n][n],offset[n],E[n][r],B[m][r],G[m][n],h[m];
};
static_assert(sizeof(Data)==(900+30+360+576+1440+48)*8);
struct Request {double q[n];};
struct Answer {double x[n]; int code,rounds;};
static_assert(sizeof(Answer)==248);
struct Working {
    double base[n],rhs[m],v[m],u[r],U[r][r],R[r][r],coords[r],lambda[r];
    int active[r],k,state,steps;
};
HD void initialize(Working& w) {
    w.k=0;w.steps=0;w.state=-1;
    for(int j=0;j<r;++j) w.u[j]=0.;
}
HD double free_point(const Data& a,const Request& b,int i){
    double t=a.offset[i];
    for(int j=0;j<n;++j) t+=a.M[i][j]*b.q[j];
    return t;
}
HD double limit(const Data& a,const Working& w,int i){
    double t=a.h[i];
    for(int j=0;j<n;++j)t-=a.G[i][j]*w.base[j];
    return t;
}
HD double violation(const Data& a,const Working& w,int i){
    double v=-w.rhs[i];
    for(int j=0;j<r;++j)v+=a.B[i][j]*w.u[j];
    return v;
}
HD double recover(const Data& a,const Working& w,int i){
    double v=w.base[i];
    for(int j=0;j<r;++j)v+=a.E[i][j]*w.u[j];
    return v;
}
// QR of B_W^T, twice modified Gram-Schmidt. Solve R^T c=d_W and R lambda=-c.
HD void project(const Data& a, Working& w){
    const int k=w.k;
    for(int j=0;j<r;++j)w.u[j]=0.;
    for(int i=0;i<k;++i){
        int row=w.active[i];
        for(int j=0;j<r;++j)w.U[i][j]=a.B[row][j];
        for(int l=0;l<i;++l)w.R[l][i]=0.;
        for(int pass=0;pass<2;++pass){
            for(int l=0;l<i;++l){
                double t=0.;
                for(int j=0;j<r;++j)t+=w.U[l][j]*w.U[i][j];
                w.R[l][i]+=t;
                for(int j=0;j<r;++j)w.U[i][j]-=t*w.U[l][j];
            }
        }
        double norm=0.;
        for(int j=0;j<r;++j)norm+=w.U[i][j]*w.U[i][j];
        double value=sqrt(norm);
        if(!(value>1e-12)){w.state=2;return;}
        w.R[i][i]=value;
        double t=w.rhs[row];
        for(int l=0;l<i;++l)t-=w.R[l][i]*w.coords[l];
        w.coords[i]=t/value;
        for(int j=0;j<r;++j){
            w.U[i][j]/=value;
            w.u[j]+=w.coords[i]*w.U[i][j];
        }
    }
    for(int i=k-1;i>=0;--i){
        double t=-w.coords[i];
        for(int j=i+1;j<k;++j)t-=w.R[i][j]*w.lambda[j];
        w.lambda[i]=t/w.R[i][i];
    }
}
HD void advance(const Data& a, Working& w){
    ++w.steps;
    int drop=-1;double mindual=-1e-9;
    for(int l=0;l<w.k;++l)if(w.lambda[l]<mindual){drop=l;mindual=w.lambda[l];}
    if(drop>=0){
        --w.k;
        for(int l=drop;l<w.k;++l)w.active[l]=w.active[l+1];
    }else{
        int add=-1;double largest=1e-9;
        for(int i=0;i<m;++i)if(w.v[i]>largest){add=i;largest=w.v[i];}
        if(add<0){w.state=0;return;}
        if(w.k>=r){w.state=3;return;}
        w.active[w.k++]=add;
    }
    if(w.steps>=capacity){w.state=1;return;}
    project(a,w);
}
static void host_solve(const Data& a,const Request& b,Answer& out){
    Working w;
    initialize(w);
    for(int i=0;i<n;++i)w.base[i]=free_point(a,b,i);
    for(int i=0;i<m;++i)w.rhs[i]=limit(a,w,i);
    do{
        for(int i=0;i<m;++i)w.v[i]=violation(a,w,i);
        advance(a,w);
    }while(w.state<0);
    for(int i=0;i<n;++i)out.x[i]=recover(a,w,i);
    out.code=w.state;out.rounds=w.steps;
}
__global__ void gpu_solve(const Data* a,const Request* qs,Answer* out){
    __shared__ Working w;
    int t=threadIdx.x,s=blockIdx.x;
    if(t==0)initialize(w);
    if(t<n)w.base[t]=free_point(*a,qs[s],t);
    __syncthreads();
    if(t<m)w.rhs[t]=limit(*a,w,t);
    __syncthreads();
    for(;;){
        if(t<m)w.v[t]=violation(*a,w,t);
        __syncthreads();
        if(t==0)advance(*a,w);
        __syncthreads();
        if(w.state>=0)break;
    }
    if(t<n)out[s].x[t]=recover(*a,w,t);
    if(t==0){out[s].code=w.state;out[s].rounds=w.steps;}
}
__global__ void blank(){}
template<class T> void receive(T* x,size_t count=1){
    if(std::fread(x,sizeof(T),count,stdin)!=count)throw std::runtime_error("input truncated");
}
template<class T> void send(const T* x,size_t count=1){
    if(std::fwrite(x,sizeof(T),count,stdout)!=count)throw std::runtime_error("write failed");
}
template<class F> long long timed(F task){
    auto start=Clock::now();
    task();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
template<class T> T* pin(size_t cnt=1){
    T* p;CUDA(cudaMallocHost(reinterpret_cast<void**>(&p),cnt*sizeof(T)));return p;
}
template<class T> T* dev(size_t cnt=1){
    T* p;CUDA(cudaMalloc(reinterpret_cast<void**>(&p),cnt*sizeof(T)));return p;
}

int main(int argc,char** argv){
    try {
        if(argc!=4)throw std::runtime_error("args: count warmups seed");
        const int count=std::stoi(argv[1]), warmup=std::stoi(argv[2]);
        if(count<1||warmup<1||count>200000||warmup>10000)throw std::runtime_error("range");
        std::mt19937 rng(std::stoul(argv[3]));
        cudaDeviceProp prop;
        CUDA(cudaGetDeviceProperties(&prop,0));
        int runtime,driver;
        CUDA(cudaRuntimeGetVersion(&runtime)); CUDA(cudaDriverGetVersion(&driver));
        std::fprintf(stderr,"Device %s, sm%d%d, runtime %d driver %d\n",prop.name,prop.major,prop.minor,runtime,driver);
        cudaStream_t stream;
        CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        Data *a=pin<Data>(),*A=dev<Data>();
        Request *q=pin<Request>(count+warmup), *Q=dev<Request>();
        Answer *answer=pin<Answer>(),*sol=dev<Answer>();
        constexpr size_t pack=23808;
        auto hbuf=pin<unsigned char>(pack), dbuf=dev<unsigned char>(pack);
        auto obuf=pin<unsigned char>(pack);
        receive(a);
        receive(q,count+warmup);
        receive(hbuf,pack);
        auto sync=[&]{CUDA(cudaStreamSynchronize(stream));};
        auto up=[&](void* gpu,const void* cpu,size_t bytes){
            CUDA(cudaMemcpyAsync(gpu,cpu,bytes,cudaMemcpyHostToDevice,stream));};
        auto down=[&](void* cpu,const void* gpu,size_t bytes){
            CUDA(cudaMemcpyAsync(cpu,gpu,bytes,cudaMemcpyDeviceToHost,stream));};
        up(A,a,sizeof(*a));sync();
        constexpr int modes=6;
        std::array<int,modes> order={0,1,2,3,4,5};
        for(int i=0;i<count+warmup;++i){
            std::shuffle(order.begin(),order.end(),rng);
            // Randomize paths inside each problem. No host allocations in measured code.
            for(int method:order){
                *answer=Answer{};
                long long ns=timed([&]{
                    switch(method){
                    case 0: host_solve(*a,q[i],*answer); break;
                    case 1:
                    case 2:
                        if(method==2)up(A,a,sizeof(*a));
                        up(Q,q+i,sizeof(*q));
                        gpu_solve<<<1,64,0,stream>>>(A,Q,sol);
                        down(answer,sol,sizeof(*answer));
                        sync(); break;
                    case 3: blank<<<1,1,0,stream>>>();sync();break;
                    case 4:
                    case 5:
                        up(dbuf,hbuf,pack);
                        down(obuf,dbuf,method==4?pack:n*sizeof(double));
                        sync();break;
                    }
                });
                if(method>=4&&std::memcmp(hbuf,obuf,method==4?pack:n*sizeof(double)))
                    throw std::runtime_error("copy mismatch");
                if(method>=1&&method<=3) CUDA(cudaGetLastError());
                int tag[2]={i-warmup,method};
                send(tag,2);send(&ns);send(answer);
            }
            if((i+1)%50==0)std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        // A genuine throughput test on the same stream using distinct right-hand sides.
        for(int B:{1,8,64,512}){
            if(B>count)continue;
            Request* batch=dev<Request>(B);
            Answer* back=dev<Answer>(B);
            Answer* host=pin<Answer>(B);
            std::array<int,2> arms={0,1};
            for(int t=0;t<105;++t){
                int j=warmup+(t*B)%(count-B+1);
                std::shuffle(arms.begin(),arms.end(),rng);
                for(int arm:arms){
                    long long ns=timed([&]{
                        if(arm==0){
                            for(int k=0;k<B;++k)host_solve(*a,q[j+k],host[k]);
                        }else{
                            up(batch,q+j,B*sizeof(*q));
                            gpu_solve<<<B,64,0,stream>>>(A,batch,back);
                            down(host,back,B*sizeof(*host));sync();
                        }
                    });
                    if(arm==1)CUDA(cudaGetLastError());
                    int tag[4]={t-5,B,arm,j};
                    send(tag,4);send(&ns);send(host,B);
                }
                if((t+1)%4==0)std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CUDA(cudaFree(batch));CUDA(cudaFree(back));CUDA(cudaFreeHost(host));
        }
        CUDA(cudaFree(A));CUDA(cudaFree(Q));CUDA(cudaFree(sol));CUDA(cudaFree(dbuf));
        CUDA(cudaFreeHost(a));CUDA(cudaFreeHost(q));CUDA(cudaFreeHost(answer));
        CUDA(cudaFreeHost(hbuf));CUDA(cudaFreeHost(obuf));CUDA(cudaStreamDestroy(stream));
        return 0;
    }catch(const std::exception& e){
        std::fprintf(stderr,"%s\n",e.what());return 2;
    }
}
