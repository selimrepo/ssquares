#include "ssquares/solver.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef SSQ_HAS_OPENCL
extern "C" bool ssq_opencl_contact_gradient(const double*,int,const int*,std::size_t,double,double*,double*,double*);
#endif
namespace ssq { namespace {
constexpr double PI=3.14159265358979323846;
struct V{double x,y;};
inline V axis(double a){return {std::cos(a),std::sin(a)};}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y;}
inline double radius(double t,double p){double d=t-p;return .5*(std::abs(std::cos(d))+std::abs(std::sin(d)));}
inline double dradius(double t,double p){double d=t-p,c=std::cos(d),s=std::sin(d);return .5*(-s*(c>=0?1.:-1.)+c*(s>=0?1.:-1.));}
struct Contact{double depth;V normal;double da,db;};
Contact contact(const Square&a,const Square&b){V d{b.x-a.x,b.y-a.y};std::array<double,4> ph{a.angle,a.angle+PI/2,b.angle,b.angle+PI/2};Contact o{};o.depth=std::numeric_limits<double>::infinity();for(double p:ph){V ax=axis(p);double q=dot(d,ax),sg=q>=0?1.:-1.;double dep=radius(a.angle,p)+radius(b.angle,p)-std::abs(q);if(dep<o.depth){o.depth=dep;o.normal={sg*ax.x,sg*ax.y};o.da=dradius(a.angle,p);o.db=dradius(b.angle,p);}}return o;}
using Pair=std::pair<int,int>;
// Cell width 1.5 exceeds the maximum possible x/y center separation of overlapping unit squares.
std::vector<Pair> neighbors(const std::vector<Square>&s){constexpr double cell=1.5;using Key=std::pair<long long,long long>;std::map<Key,std::vector<int>> grid;for(int i=0;i<(int)s.size();++i)grid[{(long long)std::floor(s[i].x/cell),(long long)std::floor(s[i].y/cell)}].push_back(i);std::vector<Pair> p;for(auto&kv:grid){auto [x,y]=kv.first;for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy){auto it=grid.find({x+dx,y+dy});if(it==grid.end())continue;for(int i:kv.second)for(int j:it->second)if(i<j)p.emplace_back(i,j);}}std::sort(p.begin(),p.end());p.erase(std::unique(p.begin(),p.end()),p.end());return p;}
struct Eval{double e=0,max_pen=0;std::vector<double>g;};
Eval energy_gradient(const std::vector<Square>&s,double side,double penalty,bool gpu){int n=(int)s.size();Eval o;o.g.assign((std::size_t)3*n,0);auto pairs=neighbors(s);bool done=false;
#ifdef SSQ_HAS_OPENCL
 if(gpu&&!pairs.empty()){std::vector<double> xyz((std::size_t)3*n);std::vector<int> ij(2*pairs.size());for(int i=0;i<n;++i){xyz[3*i]=s[i].x;xyz[3*i+1]=s[i].y;xyz[3*i+2]=s[i].angle;}for(std::size_t k=0;k<pairs.size();++k){ij[2*k]=pairs[k].first;ij[2*k+1]=pairs[k].second;}double e=0,m=0;if(ssq_opencl_contact_gradient(xyz.data(),n,ij.data(),pairs.size(),penalty,&e,o.g.data(),&m)){o.e=e;o.max_pen=m;done=true;}}
#else
 (void)gpu;
#endif
 if(!done){int nt=
#ifdef _OPENMP
 omp_in_parallel()?1:std::max(1,omp_get_max_threads());
#else
 1;
#endif
 std::vector<std::vector<double>> tg((std::size_t)nt,std::vector<double>((std::size_t)3*n));std::vector<double>te((std::size_t)nt),tm((std::size_t)nt);
#ifdef _OPENMP
#pragma omp parallel if(!omp_in_parallel())
#endif
 { 
#ifdef _OPENMP
 int tid=omp_get_thread_num();
#pragma omp for schedule(static)
#else
 int tid=0;
#endif
 for(std::ptrdiff_t k=0;k<(std::ptrdiff_t)pairs.size();++k){int i=pairs[k].first,j=pairs[k].second;auto c=contact(s[i],s[j]);if(c.depth<=0)continue;double f=2*penalty*c.depth;te[tid]+=penalty*c.depth*c.depth;tm[tid]=std::max(tm[tid],c.depth);auto&g=tg[tid];g[3*i]-=f*c.normal.x;g[3*i+1]-=f*c.normal.y;g[3*i+2]+=f*c.da;g[3*j]+=f*c.normal.x;g[3*j+1]+=f*c.normal.y;g[3*j+2]+=f*c.db;}}
 for(int t=0;t<nt;++t){o.e+=te[t];o.max_pen=std::max(o.max_pen,tm[t]);for(std::size_t k=0;k<o.g.size();++k)o.g[k]+=tg[t][k];}}
 for(int i=0;i<n;++i){auto&q=s[i];double h=radius(q.angle,0),dh=dradius(q.angle,0);std::array<double,4>p{h-q.x,h-q.y,q.x+h-side,q.y+h-side};std::array<std::array<double,3>,4>dg{{{{-1,0,dh}},{{0,-1,dh}},{{1,0,dh}},{{0,1,dh}}}};for(int k=0;k<4;++k)if(p[k]>0){o.e+=penalty*p[k]*p[k];double f=2*penalty*p[k];for(int d=0;d<3;++d)o.g[3*i+d]+=f*dg[k][d];o.max_pen=std::max(o.max_pen,p[k]);}}return o;}
std::vector<Square> initial_layout(int n){int m=(int)std::ceil(std::sqrt((double)n));std::vector<Square>s;s.reserve(n);for(int i=0;i<n;++i)s.push_back({.52+1.015*(i%m),.52+1.015*(i/m),0});return s;}
void normalize(std::vector<Square>&s){if(s.empty())return;double x=1e100,y=1e100;for(auto&q:s){double h=radius(q.angle,0);x=std::min(x,q.x-h);y=std::min(y,q.y-h);}for(auto&q:s){q.x-=x;q.y-=y;}}
}
double bounding_side(const std::vector<Square>&s){if(s.empty())return 0;double lx=1e100,ly=1e100,hx=-1e100,hy=-1e100;for(auto&q:s){double x=radius(q.angle,0),y=radius(q.angle,PI/2);lx=std::min(lx,q.x-x);hx=std::max(hx,q.x+x);ly=std::min(ly,q.y-y);hy=std::max(hy,q.y+y);}return std::max(hx-lx,hy-ly);}
double max_pair_overlap(const std::vector<Square>&s){double m=0;for(auto [i,j]:neighbors(s))m=std::max(m,contact(s[i],s[j]).depth);return m;}
bool validate(const std::vector<Square>&s,double eps){double side=bounding_side(s);for(auto&q:s){double x=radius(q.angle,0),y=radius(q.angle,PI/2);if(q.x-x < -eps||q.y-y < -eps||q.x+x>side+eps||q.y+y>side+eps)return false;}return max_pair_overlap(s)<=eps;}
Solution solve(int n,const Config&cfg){if(n<1)throw std::invalid_argument("n must be >= 1");std::mt19937_64 rng(cfg.seed+(std::uint64_t)n*0x9e3779b97f4a7c15ULL);std::uniform_real_distribution<double>pert(-1,1);Solution best;best.n=n;best.side=std::numeric_limits<double>::infinity();for(int r=0;r<std::max(1,cfg.restarts);++r){auto s=initial_layout(n);if(r)for(auto&q:s){q.x+=.08*pert(rng);q.y+=.08*pert(rng);q.angle+=.15*pert(rng);}normalize(s);double side=std::max(bounding_side(s),std::sqrt((double)n)+1.);for(int stage=0;stage<8;++stage){double target=std::max(std::sqrt((double)n)+.01,side-(side-std::sqrt((double)n))*.16);double lr=cfg.learning_rate;int count=std::max(10,cfg.iterations/8);for(int it=0;it<count;++it){auto ev=energy_gradient(s,target,cfg.penalty,cfg.use_opencl);double norm=0;for(double v:ev.g)norm+=v*v;norm=std::sqrt(norm)+1e-12;double step=lr*std::min(1.,8./norm);for(std::size_t i=0;i<s.size();++i){s[i].x-=step*ev.g[3*i];s[i].y-=step*ev.g[3*i+1];s[i].angle-=step*.35*ev.g[3*i+2];double t=cfg.initial_temperature*(1.-(double)it/(count+1));if(t>0){s[i].x+=t*.025*pert(rng);s[i].y+=t*.025*pert(rng);s[i].angle+=t*.015*pert(rng);}}if(it%400==399)lr*=.82;}normalize(s);double actual=bounding_side(s),overlap=max_pair_overlap(s);if(overlap<1e-6&&actual<best.side&&validate(s,2e-6)){best.side=actual;best.squares=s;best.overlap=overlap;best.valid=true;}side=std::min(side,actual);}}if(!best.valid){best.squares=initial_layout(n);normalize(best.squares);best.side=bounding_side(best.squares);best.overlap=max_pair_overlap(best.squares);best.valid=validate(best.squares,1e-7);}return best;}
void write_submission(const std::string&path,const std::vector<Solution>&sols){std::ofstream f(path);if(!f)throw std::runtime_error("cannot open output: "+path);f<<"id,n,square_id,x,y,angle\n"<<std::setprecision(17);std::size_t id=0;for(auto&sol:sols)for(std::size_t i=0;i<sol.squares.size();++i){auto&q=sol.squares[i];f<<id++<<','<<sol.n<<','<<i<<','<<q.x<<','<<q.y<<','<<q.angle<<'\n';}}
}
