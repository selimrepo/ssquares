#include "ssquares/solver.hpp"
#include <cassert>
#include <cmath>
int main() {
  std::vector<ssq::Square> one{{0.5,0.5,0.0}};
  assert(std::abs(ssq::bounding_side(one)-1.0)<1e-10);
  assert(ssq::validate(one));
  std::vector<ssq::Square> apart{{0.5,0.5,0.0},{1.5,0.5,0.0}};
  assert(ssq::max_pair_overlap(apart)<1e-10);
  std::vector<ssq::Square> overlap{{0.5,0.5,0.0},{1.2,0.5,0.0}};
  assert(ssq::max_pair_overlap(overlap)>0.29);
  auto s=ssq::solve(1,ssq::Config{.iterations=80,.restarts=1,.threads=1});
  assert(s.n==1 && !s.squares.empty());
  return 0;
}
