#include "ssquares/solver.hpp"
#include <cassert>
#include <cmath>
int main(){std::vector<ssq::Square>one{{.5,.5,0}};assert(std::abs(ssq::bounding_side(one)-1)<1e-10);assert(ssq::validate(one));std::vector<ssq::Square>apart{{.5,.5,0},{1.5,.5,0}};assert(ssq::max_pair_overlap(apart)<1e-10);std::vector<ssq::Square>overlap{{.5,.5,0},{1.2,.5,0}};assert(ssq::max_pair_overlap(overlap)>.29);std::vector<ssq::Square>boundary{{1.49,.75,0},{2.19,.75,0}};assert(ssq::max_pair_overlap(boundary)>.29);auto s=ssq::solve(1,ssq::Config{.iterations=80,.restarts=1,.threads=1,.use_opencl=false});assert(s.n==1&&!s.squares.empty());return 0;}
