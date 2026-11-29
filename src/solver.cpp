#include "ssquares/solver.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ssq {
namespace {
constexpr double PI = 3.14159265358979323846;
struct V { double x,y; };
inline V axis(double a) { return {std::cos(a),std::sin(a)}; }
inline double dot(V a,V b) { return a.x*b.x+a.y*b.y; }
inline V perp(V a) { return {-a.y,a.x}; }
inline double radius(double theta,double phi) {
    const double d=theta-phi;
    return 0.5*(std::abs(std::cos(d))+std::abs(std::sin(d)));
}
inline double dradius(double theta,double phi) {
    const double d=theta-phi, c=std::cos(d), s=std::sin(d);
    return 0.5*(-s*(c>=0?1.0:-1.0)+c*(s>=0?1.0:-1.0));
}
struct PairContact { double depth; V normal; double da,db; };
PairContact contact(const Square& a,const Square& b) {
    const V d{b.x-a.x,b.y-a.y};
    const std::array<double,4> ph{a.angle,a.angle+PI/2,b.angle,b.angle+PI/2};
    double best=std::numeric_limits<double>::infinity();
    PairContact out{};
    for(int k=0;k<4;++k) {
        const V ax=axis(ph[k]);
        const double q=dot(d,ax), sign=q>=0?1.0:-1.0;
        const double ra=radius(a.angle,ph[k]), rb=radius(b.angle,ph[k]);
        const double dep=ra+rb-std::abs(q);
        if(dep<best) {
            best=dep; out.depth=dep; out.normal={sign*ax.x,sign*ax.y};
            out.da=dradius(a.angle,ph[k]); out.db=dradius(b.angle,ph[k]);
        }
    }
    return out;
}
struct Eval { double e{}; std::vector<double> g; double max_pen{}; };
Eval energy_gradient(const std::vector<Square>& s,double side,double penalty) {
    const int n=static_cast<int>(s.size());
    Eval out; out.g.assign(static_cast<std::size_t>(3*n),0.0);
    const int nt =
#ifdef _OPENMP
      std::max(1,omp_get_max_threads());
#else
      1;
#endif
    std::vector<std::vector<double>> tg(static_cast<std::size_t>(nt),std::vector<double>(static_cast<std::size_t>(3*n),0.0));
    std::vector<double> te(static_cast<std::size_t>(nt),0.0), tm(static_cast<std::size_t>(nt),0.0);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid=omp_get_thread_num();
#pragma omp for schedule(dynamic,8)
#else
      const int tid=0;
#endif
      for(int i=0;i<n;++i) {
        const Square& a=s[static_cast<std::size_t>(i)];
        auto& g=tg[static_cast<std::size_t>(tid)];
        for(int j=i+1;j<n;++j) {
          const auto c=contact(a,s[static_cast<std::size_t>(j)]);
          if(c.depth>0.0) {
            const double f=2.0*penalty*c.depth;
            te[static_cast<std::size_t>(tid)]+=penalty*c.depth*c.depth;
            tm[static_cast<std::size_t>(tid)]=std::max(tm[static_cast<std::size_t>(tid)],c.depth);
            const double gx=-f*c.normal.x, gy=-f*c.normal.y;
            g[3*i]+=gx; g[3*i+1]+=gy;
            g[3*j]-=gx; g[3*j+1]-=gy;
            // Rotational derivative of projected support radii; axis-rotation
            // terms are omitted, making this a stable quasi-gradient.
            g[3*i+2]+=f*c.da;
            g[3*j+2]+=f*c.db;
          }
        }
      }
    }
    for(int t=0;t<nt;++t) {
      out.e+=te[static_cast<std::size_t>(t)];
      out.max_pen=std::max(out.max_pen,tm[static_cast<std::size_t>(t)]);
      for(std::size_t k=0;k<out.g.size();++k) out.g[k]+=tg[static_cast<std::size_t>(t)][k];
    }
    // Four unilateral wall contacts for each rigid square.
    for(int i=0;i<n;++i) {
      const auto& q=s[static_cast<std::size_t>(i)];
      const double h=radius(q.angle,0.0);
      const double dh=dradius(q.angle,0.0);
      const std::array<double,4> p{h-q.x,h-q.y,q.x+h-side,q.y+h-side};
      const std::array<std::array<double,3>,4> dg{{
        {{-1,0,dh}},{{0,-1,dh}},{{1,0,dh}},{{0,1,dh}}
      }};
      for(int k=0;k<4;++k) if(p[k]>0) {
        out.e+=penalty*p[k]*p[k];
        const double f=2*penalty*p[k];
        for(int d=0;d<3;++d) out.g[3*i+d]+=f*dg[k][d];
        out.max_pen=std::max(out.max_pen,p[k]);
      }
    }
    return out;
}
std::vector<Square> initial_layout(int n) {
    const int m=static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
    const double spacing=1.015;
    std::vector<Square> s; s.reserve(static_cast<std::size_t>(n));
    for(int i=0;i<n;++i) {
      const int row=i/m,col=i%m;
      const double stagger=(row&1)?0.0:0.0;
      s.push_back({0.52+spacing*(col+stagger),0.52+spacing*row,0.0});
    }
    return s;
}
void normalize(std::vector<Square>& s) {
    if(s.empty()) return;
    double minx=1e100,miny=1e100;
    for(const auto& q:s) {
      const double h=radius(q.angle,0);
      minx=std::min(minx,q.x-h); miny=std::min(miny,q.y-h);
    }
    for(auto& q:s) { q.x-=minx; q.y-=miny; }
}
}
double bounding_side(const std::vector<Square>& s) {
    if(s.empty()) return 0;
    double loX=1e100,loY=1e100,hiX=-1e100,hiY=-1e100;
    for(const auto& q:s) {
      const double hx=radius(q.angle,0), hy=radius(q.angle,PI/2);
      loX=std::min(loX,q.x-hx); hiX=std::max(hiX,q.x+hx);
      loY=std::min(loY,q.y-hy); hiY=std::max(hiY,q.y+hy);
    }
    return std::max(hiX-loX,hiY-loY);
}
double max_pair_overlap(const std::vector<Square>& s) {
    double m=0;
    for(std::size_t i=0;i<s.size();++i)
      for(std::size_t j=i+1;j<s.size();++j) m=std::max(m,contact(s[i],s[j]).depth);
    return m;
}
bool validate(const std::vector<Square>& s,double eps) {
    for(const auto& q:s) {
      const double hx=radius(q.angle,0),hy=radius(q.angle,PI/2);
      if(q.x-hx < -eps || q.y-hy < -eps) return false;
      const double side=bounding_side(s);
      if(q.x+hx > side+eps || q.y+hy > side+eps) return false;
    }
    return max_pair_overlap(s)<=eps;
}
Solution solve(int n,const Config& cfg) {
    if(n<1) throw std::invalid_argument("n must be >= 1");
#ifdef _OPENMP
    if(cfg.threads>0) omp_set_num_threads(cfg.threads);
#endif
    std::mt19937_64 rng(cfg.seed+static_cast<std::uint64_t>(n)*0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> unit(0.0,1.0), perturb(-1.0,1.0);
    Solution best; best.n=n; best.side=std::numeric_limits<double>::infinity();
    for(int restart=0;restart<std::max(1,cfg.restarts);++restart) {
      auto s=initial_layout(n);
      if(restart>0) for(auto& q:s) { q.x+=0.08*perturb(rng); q.y+=0.08*perturb(rng); q.angle+=0.15*perturb(rng); }
      normalize(s);
      double side=std::max(bounding_side(s),std::sqrt(static_cast<double>(n))+1.0);
      // Continuation: reduce the container only after the current contact
      // system has relaxed. The best fully feasible incumbent is immutable.
      for(int stage=0;stage<8;++stage) {
        const double target=std::max(std::sqrt(static_cast<double>(n))+0.01,
              side-(side-std::sqrt(static_cast<double>(n)))*0.16);
        double lr=cfg.learning_rate;
        for(int it=0;it<cfg.iterations/8;++it) {
          auto ev=energy_gradient(s,target,cfg.penalty);
          const double t=cfg.initial_temperature*(1.0-static_cast<double>(it)/(cfg.iterations/8+1));
          double norm=0;
          for(double v:ev.g) norm+=v*v;
          norm=std::sqrt(norm)+1e-12;
          const double step=lr*std::min(1.0,8.0/norm);
          for(std::size_t i=0;i<s.size();++i) {
            s[i].x-=step*ev.g[3*i];
            s[i].y-=step*ev.g[3*i+1];
            s[i].angle-=step*0.35*ev.g[3*i+2];
            if(t>0) {
              s[i].x+=t*0.025*perturb(rng);
              s[i].y+=t*0.025*perturb(rng);
              s[i].angle+=t*0.015*perturb(rng);
            }
          }
          if((it%400)==399) lr*=0.82;
        }
        normalize(s);
        const double actual=bounding_side(s);
        const double overlap=max_pair_overlap(s);
        if(overlap<1e-6 && actual<best.side && validate(s,2e-6)) {
          best.side=actual; best.squares=s; best.overlap=overlap; best.valid=true;
        }
        side=std::min(side,actual);
      }
    }
    if(!best.valid) {
      best.squares=initial_layout(n); normalize(best.squares);
      best.side=bounding_side(best.squares);
      best.overlap=max_pair_overlap(best.squares);
      best.valid=validate(best.squares,1e-7);
    }
    return best;
}
void write_submission(const std::string& path,const std::vector<Solution>& sols) {
    std::ofstream f(path);
    if(!f) throw std::runtime_error("cannot open output: "+path);
    f<<"id,n,square_id,x,y,angle\n"<<std::setprecision(17);
    std::size_t id=0;
    for(const auto& sol:sols) for(std::size_t i=0;i<sol.squares.size();++i) {
      const auto& q=sol.squares[i];
      f<<id++<<','<<sol.n<<','<<i<<','<<q.x<<','<<q.y<<','<<q.angle<<'\n';
    }
}
}
