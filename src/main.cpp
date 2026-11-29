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
int main(int argc,char**argv){try{int max_n=1000,threads=0,iterations=6000,restarts=3;std::uint64_t seed=20261129;std::string output="submission.csv";bool gpu=true;po::options_description d("Squares in Squares solver options");d.add_options()("help,h","show help")("max-n",po::value<int>(&max_n)->default_value(1000),"solve n=1..max-n")("threads,j",po::value<int>(&threads)->default_value(0),"total OpenMP workers")("iterations",po::value<int>(&iterations)->default_value(6000),"iterations per continuation schedule")("restarts",po::value<int>(&restarts)->default_value(3),"restarts per n")("seed",po::value<std::uint64_t>(&seed)->default_value(20261129),"seed")("opencl",po::value<bool>(&gpu)->default_value(true),"enable GPU contact/gradient path")("output,o",po::value<std::string>(&output)->default_value("submission.csv"),"CSV output");po::variables_map vm;po::store(po::parse_command_line(argc,argv,d),vm);po::notify(vm);if(vm.count("help")){std::cout<<d<<'\n';return 0;}if(max_n<1||max_n>1000)throw std::runtime_error("--max-n must be in [1,1000]");ssq::Config cfg;cfg.iterations=std::max(80,iterations);cfg.restarts=std::max(1,restarts);cfg.threads=threads;cfg.seed=seed;cfg.use_opencl=gpu;std::vector<ssq::Solution>sols((std::size_t)max_n);
#ifdef _OPENMP
 int workers=threads>0?threads:omp_get_max_threads();omp_set_dynamic(0);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
#endif
 for(int n=1;n<=max_n;++n){auto s=ssq::solve(n,cfg);sols[(std::size_t)n-1]=std::move(s);
#ifdef _OPENMP
#pragma omp critical(ssq_log)
#endif
 {auto&q=sols[(std::size_t)n-1];std::cout<<"n="<<n<<" side="<<q.side<<" overlap="<<q.overlap<<" valid="<<q.valid<<'\n';}}
 ssq::write_submission(output,sols);std::cout<<"wrote "<<output<<'\n';return 0;}catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 2;}}
