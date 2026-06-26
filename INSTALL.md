# INSTALL.md

This guide covers local setup for the CPU-only path and the CUDA GPU path.

The repository is designed to build cleanly on Linux with CMake. The CPU examples require a C++20 compiler. The CUDA examples require NVIDIA CUDA Toolkit and an NVIDIA GPU driver.

## 1. Hardware and software assumptions

### CPU-only path

Minimum:

- Linux x86_64 or aarch64
- GCC 11+ or Clang 14+
- CMake 3.24+
- Make

Recommended for the current lab:

- Ubuntu 24.04 or newer
- GCC 13 or newer
- CMake 3.28 or newer

The CPU files use:

```cpp
#include <bit>
std::popcount(value)
```

That means the CPU demos must compile as C++20 or newer.

### CUDA GPU path

Minimum:

- NVIDIA GPU
- NVIDIA driver compatible with your CUDA toolkit
- CUDA Toolkit with `nvcc`
- CMake 3.24+

For Node1 with RTX 5060 Ti / Blackwell:

- use a CUDA Toolkit that supports `sm_120`, such as the locally configured CUDA 13.3 environment,
- configure with `-DCMAKE_CUDA_ARCHITECTURES=120`.

## 2. Install common build tools

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y build-essential cmake make git
```

Check versions:

```bash
g++ --version
cmake --version
make --version
```

## 3. CPU-only build

From the repository root:

```bash
make cpu
make run-cpu
```

Manual CMake equivalent:

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CPU=ON \
  -DBUILD_CUDA=OFF

cmake --build build-cpu -j"$(nproc)"
./scripts/run_cpu.sh build-cpu/bin
```

Run CTest:

```bash
ctest --test-dir build-cpu --output-on-failure
```

## 4. CUDA build for RTX 5060 Ti / Blackwell

Load your CUDA environment first if you use a custom environment file:

```bash
source ~/.config/cuda-13.3.env
```

Verify CUDA:

```bash
which nvcc
nvcc --version
nvidia-smi
```

Build with compute capability 12.0 / `sm_120`:

```bash
make gpu CUDA_ARCH=120
make run-gpu CUDA_ARCH=120
```

Manual CMake equivalent:

```bash
cmake -S . -B build-gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CPU=ON \
  -DBUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build-gpu -j"$(nproc)"
./scripts/run_gpu.sh build-gpu/bin
```

Run CTest:

```bash
ctest --test-dir build-gpu --output-on-failure
```

## 5. CUDA build for other GPUs

Change the architecture:

```bash
make gpu CUDA_ARCH=86   # example: Ampere-class target
make gpu CUDA_ARCH=89   # example: Ada-class target
```

Or configure manually:

```bash
cmake -S . -B build-gpu \
  -DBUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-gpu -j"$(nproc)"
```

## 6. Build without Makefile

The Makefile is a convenience wrapper. You can always use CMake directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA=OFF
cmake --build build -j"$(nproc)"
```

With CUDA:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j"$(nproc)"
```

## 7. Single-file manual compilation

CPU example:

```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  src/cpu/2.occupancy_of_low_and_high_nibbles.cpp \
  -o occupancy_cpu
./occupancy_cpu
```

CUDA example for RTX 5060 Ti / Blackwell:

```bash
nvcc -std=c++17 -O3 -arch=sm_120 \
  src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu \
  -o occupancy_cuda
./occupancy_cuda
```

## 8. Profiling setup

Nsight Compute CLI is optional but useful:

```bash
which ncu
ncu --version
```

Build GPU demos first:

```bash
make gpu CUDA_ARCH=120
```

Profile all CUDA demos:

```bash
./scripts/profile_cuda.sh build-gpu/bin profile-results
```

This creates text logs and `.ncu-rep` reports under `profile-results/`.

## 9. Troubleshooting

### `std::popcount` is not a member of `std`

Cause: compiling as C++17 or older.

Fix:

```bash
g++ -std=c++20 ...
```

The CMake project already sets CPU demos to C++20.

### `nvcc fatal: Value 'sm_120' is not defined`

Cause: the selected CUDA Toolkit does not know the `sm_120` architecture.

Fix options:

1. Use a newer CUDA Toolkit that supports the GPU architecture.
2. Source the correct CUDA environment:

```bash
source ~/.config/cuda-13.3.env
```

3. Use the architecture for your GPU:

```bash
make gpu CUDA_ARCH=89
```

### CMake cannot find CUDA

Check:

```bash
which nvcc
nvcc --version
```

Then configure with an explicit compiler:

```bash
cmake -S . -B build-gpu \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DBUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
```

### GPU program runs but reports CUDA runtime error

Check driver/GPU visibility:

```bash
nvidia-smi
```

Common causes:

- driver not loaded,
- wrong CUDA runtime in `LD_LIBRARY_PATH`,
- building for an unsupported architecture,
- running inside a container without GPU access.

### Source-tree audit fails

Run:

```bash
./scripts/check_source_tree.sh
```

If it reports an ELF or binary file under `src/`, remove that file before publishing. Source folders should contain text source only.
