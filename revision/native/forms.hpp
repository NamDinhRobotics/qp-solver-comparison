#pragma once
#include "interface.hpp"

namespace native {
// Stage information for the constant-linearisation SRBD model. All timers
// which include construction start from this same representation.
struct Model {
    int N;
    M A,B,C;
    V wx,wu,h,x0,xref;
};

struct Elimination {
    M sx,utq;
    Dense problem;
    void update(const Model& model) {
        problem.q.noalias()=utq*(sx*model.x0-model.xref);
    }
    explicit Elimination(const Model& model) {
        const int n=model.N;
        sx.resize(13*n,13);
        M su=M::Zero(13*n,12*n);
        M power=M::Identity(13,13);
        // Column blocks are shifted impulse responses. Reuse a block only
        // within this rebuild, where A and B are constant across the horizon.
        for(int k=0;k<n;++k) {
            const M impulse=power*model.B;
            for(int j=0;j<n-k;++j) su.block(13*(k+j),12*j,13,12)=impulse;
            power=power*model.A;
            sx.middleRows(13*k,13)=power;
        }
        utq=su.transpose()*model.wx.replicate(n,1).asDiagonal();
        problem.P.noalias()=utq*su;
        problem.P.diagonal()+=model.wu.replicate(n,1);
        problem.P=(0.5*(problem.P+problem.P.transpose())).eval();
        problem.A.resize(0,12*n); problem.b.resize(0);
        problem.G=M::Zero(24*n,12*n);
        for(int k=0;k<n;++k) problem.G.block(24*k,12*k,24,12)=model.C;
        problem.h=model.h.replicate(n,1);
        update(model);
    }
};

struct Stages {
    Sparse problem;
    void update(const Model& model) {
        problem.b.head(13).noalias()=model.A*model.x0;
        problem.q.head(13*model.N)=-model.wx.replicate(model.N,1).cwiseProduct(model.xref);
    }
    explicit Stages(const Model& model) {
        const int n=model.N;
        problem.P.resize(25*n,25*n);
        problem.A.resize(13*n,25*n);
        problem.G.resize(24*n,25*n);
        using Triples=std::vector<Eigen::Triplet<double>>;
        Triples weights,dyn,bounds;
        weights.reserve(25*n); dyn.reserve(90*n); bounds.reserve(48*n);
        const auto add=[](Triples& list,int r,int c,const M& mat,double sign){
            for(int j=0;j<mat.cols();++j)
                for(int i=0;i<mat.rows();++i)
                    if(mat(i,j)!=0.) list.emplace_back(r+i,c+j,sign*mat(i,j));
        };
        for(int k=0;k<n;++k) {
            int x=13*k, u=13*n+12*k;
            for(int i=0;i<13;++i) {
                weights.emplace_back(x+i,x+i,model.wx(i));
                dyn.emplace_back(x+i,x+i,1.);
            }
            for(int i=0;i<12;++i) weights.emplace_back(u+i,u+i,model.wu(i));
            if(k) add(dyn,x,x-13,model.A,-1.);
            add(dyn,x,u,model.B,-1.);
            add(bounds,24*k,u,model.C,1.);
        }
        problem.P.setFromTriplets(weights.begin(),weights.end());
        problem.A.setFromTriplets(dyn.begin(),dyn.end());
        problem.G.setFromTriplets(bounds.begin(),bounds.end());
        problem.q=V::Zero(25*n); problem.b=V::Zero(13*n);
        problem.h=model.h.replicate(n,1);
        update(model);
    }
};

template<class T>
void equal_forms(const QP<T>& a, const QP<T>& b) {
    auto close=[](const auto& x,const auto& y) {
        return (x-y).norm() <= 1.e-11 * std::max(1.,y.norm());
    };
    require(close(a.P,b.P)&&close(a.q,b.q)&&close(a.A,b.A)&&close(a.b,b.b)
            &&close(a.G,b.G)&&close(a.h,b.h),"rebuilt model does not match supplied model");
}
}
