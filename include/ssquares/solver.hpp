#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ssq {
struct Square { double x{}, y{}, angle{}; };
struct Config {
    int iterations = 6000;
    int restarts = 3;
    int threads = 0;
    std::uint64_t seed = 20261129;
    double initial_temperature = 0.025;
    double penalty = 80.0;
    double learning_rate = 0.008;
    bool use_opencl = true;
};
struct Solution {
    int n{};
    double side{};
    std::vector<Square> squares;
    double overlap{};
    bool valid{};
};
Solution solve(int n, const Config& cfg);
double bounding_side(const std::vector<Square>& s);
double max_pair_overlap(const std::vector<Square>& s);
bool validate(const std::vector<Square>& s, double eps = 1e-7);
void write_submission(const std::string& path, const std::vector<Solution>& solutions);
}
