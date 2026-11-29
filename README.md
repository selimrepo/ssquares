# Squares in Squares — C++20 contact-mechanics optimizer

Research-oriented solver for Kaggle's Squares in Squares task: pack n non-overlapping unit squares into a tight axis-aligned square.

## Numerical model
Each square is a rigid four-node element with generalized coordinates (x, y, angle). Unilateral penalty contacts use the four separating axes (two local axes per square), plus four wall constraints. A continuation schedule reduces the target container; independent restarts use deterministic per-n random streams. OpenMP parallelizes pair-contact assembly using thread-local gradient buffers.

This is a rigid-body contact / FEM-inspired formulation, not a deformable continuum FEM model. Squares remain rigid, as required by the competition. The optional OpenCL backend is a GPU SAT pair-penalty diagnostic; the optimizer's gradient assembly remains OpenMP CPU based. If OpenCL is unavailable, CMake builds the CPU path.

## Dependencies
C++20, CMake >= 3.24, Ninja, Conan 2, Boost.Program_options (Conan), OpenMP, optional OpenCL SDK and driver.

## Build

    python -m pip install --upgrade conan
    conan profile detect --force
    conan install . --output-folder=build --build=missing -s build_type=Release
    cmake -S . -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=build/generators/conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DSSQ_ENABLE_OPENCL=ON
    cmake --build build --config Release -j
    ctest --test-dir build --output-on-failure

If OpenCL is unavailable, set SSQ_ENABLE_OPENCL=OFF.

## Run

    ./build/ssquares --max-n 100 --threads 16 --iterations 6000 --restarts 3 --seed 20261129 --output submission.csv

Full sweep: --max-n 1000. Partial submissions are supported. CSV columns: id,n,square_id,x,y,angle.

## Research status and limitations
- Heuristic only; no global-optimality proof.
- First architecture, not yet a competition-grade result. Narrow phase currently checks all pairs (quadratic); spatial hashing/sweep-and-prune, L-BFGS or augmented-Lagrangian refinement, and full GPU gradient assembly are future improvements.
- OpenCL diagnostic is isolated and not currently called by the CLI optimization loop.
- Always validate output with the official Kaggle validator. Numerical tolerances and precision need validation against its exact rules.

Same seed/compiler/floating-point settings/thread count should reproduce initial streams; OpenMP reduction ordering may vary by runtime.
