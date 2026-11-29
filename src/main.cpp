#include "ssquares/solver.hpp"
#include <boost/program_options.hpp>
#include <algorithm>
#include <exception>
#include <iostream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace po=boost::program_options;
int main(int argc,char** argv) {
  try {
    int max_n=1000,threads=0,iterations=6000,restarts=3;
    std::uint64_t seed=20261129;
    std::string output="submission.csv";
    po::options_description desc("Squares in Squares solver options");
    desc.add_options()
      ("help,h","show help")
      ("max-n",po::value<int>(&max_n)->default_value(1000),"solve n=1..max-n")
      ("threads,j",po::value<int>(&threads)->default_value(0),"OpenMP threads (0=runtime default)")
      ("iterations",po::value<int>(&iterations)->default_value(6000),"iterations per continuation schedule")
      ("restarts",po::value<int>(&restarts)->default_value(3),"independent restarts per n")
      ("seed",po::value<std::uint64_t>(&seed)->default_value(20261129),"deterministic seed")
      ("output,o",po::value<std::string>(&output)->default_value("submission.csv"),"Kaggle CSV output");
    po::variables_map vm; po::store(po::parse_command_line(argc,argv,desc),vm); po::notify(vm);
    if(vm.count("help")) { std::cout<<desc<<'\n'; return 0; }
    if(max_n<1||max_n>1000) throw std::runtime_error("--max-n must be in [1,1000]");
    ssq::Config cfg; cfg.iterations=std::max(80,iterations); cfg.restarts=std::max(1,restarts); cfg.threads=threads; cfg.seed=seed;
    std::vector<ssq::Solution> sols; sols.reserve(static_cast<std::size_t>(max_n));
    for(int n=1;n<=max_n;++n) {
      auto sol=ssq::solve(n,cfg);
      std::cout<<"n="<<n<<" side="<<sol.side<<" overlap="<<sol.overlap<<" valid="<<sol.valid<<'\n';
      sols.push_back(std::move(sol));
    }
    ssq::write_submission(output,sols);
    std::cout<<"wrote "<<output<<'\n';
    return 0;
  } catch(const std::exception& e) { std::cerr<<"error: "<<e.what()<<'\n'; return 2; }
}
