#!/usr/bin/env python3
"""Cross-platform build helper for Squares in Squares.

Examples:
  python build.py
  python build.py --generator vs2022 --opencl on
  python build.py --generator ninja --opencl off --clean
  python build.py --no-tests
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command: list[str], *, cwd: Path = ROOT) -> None:
    print("\n>", subprocess.list2cmdline(command) if os.name == "nt" else " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def require_tool(name: str, install_hint: str | None = None) -> str:
    path = shutil.which(name)
    if not path:
        message = f"Required tool not found: {name}"
        if install_hint:
            message += f"\n{install_hint}"
        raise RuntimeError(message)
    return path


def choose_generator(requested: str) -> tuple[str, str | None]:
    if requested == "ninja":
        require_tool("ninja", "Install Ninja and reopen the terminal: https://ninja-build.org/")
        return "Ninja", None
    if requested == "make":
        require_tool("make", "Install make using your operating system package manager.")
        return "Unix Makefiles", None
    if requested == "vs2022":
        if os.name != "nt":
            raise RuntimeError("The vs2022 generator is available only on Windows.")
        require_tool("cmake")
        return "Visual Studio 17 2022", "x64"

    # Auto selection: prefer Ninja; fall back to the platform's native generator.
    if shutil.which("ninja"):
        return "Ninja", None
    if os.name == "nt":
        require_tool("cmake")
        # CMake discovers the installed Visual Studio instance.
        return "Visual Studio 17 2022", "x64"
    require_tool("make", "Install make using your operating system package manager.")
    return "Unix Makefiles", None


def main() -> int:
    parser = argparse.ArgumentParser(description="Configure, build and test ssquares.")
    parser.add_argument("--generator", choices=("auto", "ninja", "vs2022", "make"), default="auto")
    parser.add_argument("--opencl", choices=("auto", "on", "off"), default="auto",
                        help="auto/on enables optional OpenCL discovery; off forces CPU-only build.")
    parser.add_argument("--build-type", choices=("Release", "RelWithDebInfo", "Debug"), default="Release")
    parser.add_argument("--jobs", type=int, default=0, help="Parallel build jobs; 0 lets CMake decide.")
    parser.add_argument("--no-tests", action="store_true", help="Skip CTest after building.")
    parser.add_argument("--clean", action="store_true", help="Delete this configuration's build directory first.")
    args = parser.parse_args()

    try:
        require_tool("cmake", "Install CMake 3.24 or newer: https://cmake.org/download/")
        require_tool("conan", "Install Conan 2: python -m pip install --upgrade conan")

        generator, architecture = choose_generator(args.generator)
        folder_name = {
            "Ninja": "ninja",
            "Visual Studio 17 2022": "vs2022",
            "Unix Makefiles": "make",
        }[generator]
        build_dir = ROOT / "build" / folder_name

        if args.clean and build_dir.exists():
            print(f"Removing {build_dir}")
            shutil.rmtree(build_dir)
        build_dir.mkdir(parents=True, exist_ok=True)

        # A separate directory per generator prevents CMake's generator-cache conflict.
        run(["conan", "profile", "detect", "--force"])
        run([
            "conan", "install", str(ROOT),
            "--output-folder", str(build_dir),
            "--build=missing",
            "-s", f"build_type={args.build_type}",
        ])

        toolchain = build_dir / "generators" / "conan_toolchain.cmake"
        if not toolchain.is_file():
            raise RuntimeError(f"Conan toolchain was not generated: {toolchain}")

        configure = [
            "cmake", "-S", str(ROOT), "-B", str(build_dir),
            "-G", generator,
            "-DCMAKE_TOOLCHAIN_FILE=" + str(toolchain),
            "-DSSQ_ENABLE_OPENCL=" + ("OFF" if args.opencl == "off" else "ON"),
            "-DSSQ_BUILD_TESTS=" + ("OFF" if args.no_tests else "ON"),
        ]
        if architecture:
            configure += ["-A", architecture]
        if generator == "Ninja" or generator == "Unix Makefiles":
            configure += ["-DCMAKE_BUILD_TYPE=" + args.build_type]
        run(configure)

        build = ["cmake", "--build", str(build_dir), "--config", args.build_type]
        if args.jobs > 0:
            build += ["--parallel", str(args.jobs)]
        else:
            build += ["--parallel"]
        run(build)

        if not args.no_tests:
            test = ["ctest", "--test-dir", str(build_dir), "--output-on-failure"]
            if generator == "Visual Studio 17 2022":
                test += ["-C", args.build_type]
            run(test)

        exe = build_dir / args.build_type / "ssquares.exe" if os.name == "nt" and generator.startswith("Visual Studio") else build_dir / "ssquares"
        if not exe.exists() and os.name == "nt":
            alternative = build_dir / "ssquares.exe"
            if alternative.exists():
                exe = alternative
        print("\nBuild completed successfully.")
        print(f"Build directory: {build_dir}")
        if exe.exists():
            print(f"Executable: {exe}")
        if args.opencl != "off":
            print("OpenCL: requested; CMake enables it only when an OpenCL SDK/loader is discoverable.")
        return 0

    except subprocess.CalledProcessError as exc:
        print(f"\nCommand failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode or 1
    except RuntimeError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
