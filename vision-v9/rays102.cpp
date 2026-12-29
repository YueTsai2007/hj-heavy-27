// CPU ray visibility against the fixed object-space mesh (millimetres).
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
using P=std::array<float,3>;
P operator-(P a,P b){for(int j=0;j<3;++j)a[j]-=b[j];return a;}
float dot(P a,P b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
P cross(P a,P b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
struct Triangle{P a,b,c;};
struct Node{P lo={1e9,1e9,1e9},hi={-1e9,-1e9,-1e9};int l=-1,r=-1,start,end;};
static std::vector<Node> tree;
static std::vector<Triangle> tri;
int build(int i,int j){
    Node n; n.start=i;n.end=j;
    for(int h=i;h<j;++h)for(P x:{tri[h].a,tri[h].b,tri[h].c})
        for(int k=0;k<3;++k){n.lo[k]=std::min(n.lo[k],x[k]);n.hi[k]=std::max(n.hi[k],x[k]);}
    if(j-i>10){
        auto extent=n.hi-n.lo;
        int k=std::max_element(extent.begin(),extent.end())-extent.begin(),mid=(i+j)/2;
        auto key=[k](const Triangle& t){return t.a[k]+t.b[k]+t.c[k];};
        std::nth_element(tri.begin()+i,tri.begin()+mid,tri.begin()+j,[&](const Triangle& a,const Triangle& b){return key(a)<key(b);});
        n.l=build(i,mid);n.r=build(mid,j);
    }
    tree.push_back(n);return int(tree.size())-1;
}
bool blocked(int id,P o,P d,P inv,float limit){
    auto &n=tree[id];float low=0,high=limit;
    for(int k=0;k<3;++k){
        float a=(n.lo[k]-o[k])*inv[k],b=(n.hi[k]-o[k])*inv[k];
        low=std::max(low,std::min(a,b));high=std::min(high,std::max(a,b));
        if(low>high)return false;
    }
    if(n.l>=0)return blocked(n.l,o,d,inv,limit)||blocked(n.r,o,d,inv,limit);
    for(int i=n.start;i<n.end;++i){
        auto &t=tri[i];P e=t.b-t.a,f=t.c-t.a,p=cross(d,f),s=o-t.a;
        float det=dot(e,p);if(std::abs(det)<1e-7f)continue;
        float u=dot(s,p)/det;if(u<0||u>1)continue;
        P q=cross(s,e);float v=dot(d,q)/det;if(v<0||u+v>1)continue;
        float a=dot(f,q)/det;if(a>0&&a<limit)return true;
    }
    return false;
}
extern "C" void setup(Triangle* t,int n){tri.assign(t,t+n);tree.clear();build(0,n);}
extern "C" void visible(P* origin,P* targets,int count,float tol,unsigned char* out){
    for(int i=0;i<count;++i){
        P d=targets[i]-*origin,inv;
        for(int k=0;k<3;++k)inv[k]=1.f/(d[k]==0?1e-15f:d[k]);
        out[i]=!blocked(int(tree.size())-1,*origin,d,inv,1-tol/std::sqrt(dot(d,d)));
    }
}
