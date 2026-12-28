// One full warp owns one request. All shuffle and ballot calls execute on
// all 32 lanes. Dot products use lanes 0..11 with zero padding to 16.
static_assert(n==30 && r==12 && m==48 && capacity==80);
constexpr unsigned full_warp=0xffffffffu;

__device__ __forceinline__ double warp_dot12(double term){
    #pragma unroll
    for(int d=8;d;d>>=1) term+=__shfl_xor_sync(full_warp,term,d);
    return __shfl_sync(full_warp,term,0);
}

// Rows 0..31 and 32..47 are considered in that order on ties. Inactive
// lanes receive zero scores. A drop passes -lambda as the first score.
__device__ __forceinline__ int warp_winner(double first,double second){
    double best=fmax(first,second);
    #pragma unroll
    for(int d=16;d;d>>=1)
        best=fmax(best,__shfl_xor_sync(full_warp,best,d));
    if(!(best>1e-9))return -1;
    unsigned low=__ballot_sync(full_warp,first==best);
    unsigned high=__ballot_sync(full_warp,second==best);
    return low ? __ffs(low)-1 : 32+__ffs(high)-1;
}

__global__ void gpu_solve(const Data* a,const Request* qs,Answer* out){
    __shared__ Working w;
    const int lane=threadIdx.x,s=blockIdx.x;
    const bool in_vector=lane<r, tail=lane+32<m;
    if(lane<n) w.base[lane]=free_point(*a,qs[s],lane);
    __syncwarp(full_warp);
    const double first_rhs=limit(*a,w,lane);
    const double second_rhs=tail ? limit(*a,w,lane+32) : 0.;
    w.rhs[lane]=first_rhs;
    if(tail) w.rhs[lane+32]=second_rhs;
    __syncwarp(full_warp);

    // Cache the rows scanned on every primal pivot. The QR step separately
    // reads the selected contiguous row in parallel across its components.
    double first_B[r],second_B[r];
    #pragma unroll
    for(int j=0;j<r;++j){
        first_B[j]=a->B[lane][j];
        second_B[j]=tail ? a->B[lane+32][j] : 0.;
    }
    // Active row indices, triangular coordinates and multipliers are
    // distributed by active slot. u is distributed by reduced dimension.
    int active=-1,k=0,state=-1,steps=0;
    double u=0.,coord=0.,dual=0.;
    while(state<0){
        ++steps;
        const bool drop=__any_sync(full_warp,lane<k && dual < -1e-9);
        int begin=k;
        if(drop){
            begin=warp_winner(lane<k ? -dual : 0.,0.);
            const int next=__shfl_sync(full_warp,active,(lane+1)&31);
            --k;
            if(lane>=begin && lane<k)active=next;
        }else{
            double v0=-first_rhs,v1=-second_rhs;
            #pragma unroll
            for(int j=0;j<r;++j){
                const double value=__shfl_sync(full_warp,u,j);
                v0+=first_B[j]*value;
                v1+=second_B[j]*value;
            }
            const int add=warp_winner(v0,v1);
            if(add<0){state=0;break;}
            if(k>=r){state=3;break;}
            if(lane==k)active=add;
            ++k;
        }
        if(steps>=capacity){state=1;break;}

        // The unchanged prefix of B_W^T has exactly the same MGS factors.
        // Appending keeps u. Removing a column invalidates its full suffix.
        // Each lane reads only its own U and R entries. The shared R array
        // is transposed, w.R[j][i] denotes the mathematical R(i,j).
        if(drop){
            u=0.;
            for(int i=0;i<begin;++i){
                const double ci=__shfl_sync(full_warp,coord,i);
                if(in_vector)u+=ci*w.U[i][lane];
            }
        }
        for(int j=begin;j<k;++j){
            const int row=__shfl_sync(full_warp,active,j);
            double z=in_vector ? a->B[row][lane] : 0.;
            double coefficient=0.;
            #pragma unroll
            for(int pass=0;pass<2;++pass){
                for(int i=0;i<j;++i){
                    const double qi=in_vector ? w.U[i][lane] : 0.;
                    const double dot=warp_dot12(qi*z);
                    if(lane==i)coefficient+=dot;
                    z-=dot*qi;
                }
            }
            const double diagonal=sqrt(warp_dot12(z*z));
            if(!(diagonal>1e-12)){state=2;break;}
            const double sum=warp_dot12(lane<j ? coefficient*coord : 0.);
            const double cj=(w.rhs[row]-sum)/diagonal;
            if(lane==j){coord=cj;coefficient=diagonal;}
            if(lane<=j)w.R[j][lane]=coefficient;
            if(in_vector){
                z/=diagonal;
                w.U[j][lane]=z;
                u+=cj*z;
            }
        }
        if(state>=0)break;

        // Solve R lambda=-c by parallel updates to the preceding rows.
        dual=lane<k ? -coord : 0.;
        for(int j=k-1;j>=0;--j){
            const double rij=lane<=j ? w.R[j][lane] : 0.;
            const double numer=__shfl_sync(full_warp,dual,j);
            const double denom=__shfl_sync(full_warp,rij,j);
            const double xj=numer/denom;
            if(lane<j)dual-=rij*xj;
            if(lane==j)dual=xj;
        }
    }
    if(in_vector)w.u[lane]=u;
    __syncwarp(full_warp);
    if(lane<n)out[s].x[lane]=recover(*a,w,lane);
    if(lane==0){out[s].code=state;out[s].rounds=steps;}
}
