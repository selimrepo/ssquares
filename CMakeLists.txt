cmake_minimum_required(VERSION 3.24)
project(ssquares VERSION 0.1.0 LANGUAGES CXX)

option(SSQ_ENABLE_OPENCL "Build the OpenCL pair-energy evaluator" ON)
option(SSQ_BUILD_TESTS "Build tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(ssquares_core src/solver.cpp)
target_include_directories(ssquares_core PUBLIC include)
target_link_libraries(ssquares_core PUBLIC OpenMP::OpenMP_CXX Boost::program_options)
# Keep IEEE behavior for robust geometric predicates; avoid fast-math.
target_compile_options(ssquares_core PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>)

if(SSQ_ENABLE_OPENCL)
  find_package(OpenCL QUIET)
  if(OpenCL_FOUND)
    target_sources(ssquares_core PRIVATE src/opencl_backend.cpp)
    target_link_libraries(ssquares_core PUBLIC OpenCL::OpenCL)
    target_compile_definitions(ssquares_core PUBLIC SSQ_HAS_OPENCL=1)
    message(STATUS "OpenCL backend enabled")
  else()
    message(STATUS "OpenCL not found; CPU/OpenMP backend will be used")
  endif()
endif()

add_executable(ssquares src/main.cpp)
target_link_libraries(ssquares PRIVATE ssquares_core)

if(SSQ_BUILD_TESTS)
  enable_testing()
  add_executable(ssquares_tests tests/test_geometry.cpp)
  target_link_libraries(ssquares_tests PRIVATE ssquares_core)
  add_test(NAME geometry COMMAND ssquares_tests)
endif()

install(TARGETS ssquares RUNTIME DESTINATION bin)
