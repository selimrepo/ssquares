# Squares in Squares — C++20 parallel contact optimizer

## Execution architecture
- Uniform spatial grid: 1.5-unit cells and a 3x3 neighboring-cell stencil produce candidate pairs instead of scanning all pairs. For unit squares, overlap implies center-coordinate separation no greater than sqrt(2) on either axis.
- OpenCL GPU kernel computes SAT penetration, active-axis normal, pair penalty energy and per-square translational/rotational quasi-gradient. The host reduces pair contributions and evaluates wall contacts. The OpenCL runtime is cached and calls are mutex-serialized. GPU initialization/execution failure falls back to the OpenMP CPU implementation.
- The n=1..max-n sweep uses OpenMP dynamic scheduling. The inner pair loop avoids nested parallelism when called from an outer worker region.
- Deterministic per-n random streams and ordered CSV output.

Rotational terms are a quasi-gradient: support-radius derivatives are included, while derivatives of the active SAT axis are omitted. It is not an exact smooth gradient at SAT-axis switches. This is rigid-body contact mechanics / FEM-inspired, not deformable continuum FEM. No global optimum guarantee.

## One-command build (Windows / Linux / macOS)

Python 3.10+, CMake 3.24+, and Conan 2 are required. Install Conan once:

    python -m pip install --upgrade conan

Then run from the repository root:

    python build.py

The script detects a build generator (Ninja when installed; otherwise Visual Studio 2022 on Windows or Unix Makefiles on Linux/macOS), installs Boost through Conan, configures CMake, builds the executable, and runs CTest.

Useful options:

    python build.py --generator vs2022 --opencl on
    python build.py --generator ninja --opencl off --clean
    python build.py --build-type RelWithDebInfo --jobs 8
    python build.py --no-tests

On Windows, install Visual Studio 2022 with the **Desktop development with C++** workload, or install Ninja. OpenCL is optional: when enabled, CMake searches for the OpenCL headers and loader; if they are not available, the project builds with the OpenMP CPU backend. NVIDIA CUDA Toolkit is not required when a compatible OpenCL SDK/loader is installed.

## Manual build
    python -m pip install --upgrade conan
    conan profile detect --force
    conan install . --output-folder=build --build=missing -s build_type=Release
    cmake -S . -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=build/generators/conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DSSQ_ENABLE_OPENCL=ON
    cmake --build build --config Release -j
    ctest --test-dir build --output-on-failure

## Run
    ./build/ssquares --max-n 1000 --threads 16 --iterations 6000 --restarts 3 --opencl true --seed 20261129 --output submission.csv

CPU-only: configure with -DSSQ_ENABLE_OPENCL=OFF and pass --opencl false. Validate with the official Kaggle validator before submission.
