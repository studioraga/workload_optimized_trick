# Workload Optimized Trick: CPU and CUDA Optimization Demos

This repository is a practical CPU/GPU optimization lab built around one recurring systems idea:

> Represent a group of work items, memory slots, lanes, tiles, or descriptors as a 32-bit bitmap, then use fast bit operations to classify and route the workload.

The source contains paired CPU and CUDA examples for:

- splitting high and low nibbles with masks,
- counting active bits with `std::popcount()` on CPU and `__popc()` on CUDA,
- selecting sparse, dense, or mixed execution paths,
- checking whether occupancy is skewed toward a specific region,
- finding allocator free slots using bit inversion, masking, and first-set-bit search,
- understanding GPU-style active-lane masks and CUDA warp ballot behavior.

The examples are intentionally small, but the pattern is important in real systems: GPU kernels, tile occupancy maps, memory allocators, descriptor rings, packet queues, schedulers, object-detection grids, and camera/AI event pipelines often compress state into bitmaps so decisions can be made with a handful of instructions.

## Repository layout

```text
.
├── CMakeLists.txt
├── Makefile
├── INSTALL.md
├── CPU_GPU_OPTIMIZATION.md
├── cmake/
│   └── CompilerOptions.cmake
├── docs/
│   ├── GITHUB_PUBLISHING.md
│   ├── PROGRAM_INDEX.md
│   └── SOURCE_AUDIT.md
├── scripts/
│   ├── check_source_tree.sh
│   ├── profile_cuda.sh
│   ├── run_cpu.sh
│   └── run_gpu.sh
└── src/
    ├── cpu/
    │   ├── 1.low_high_occupancy_bitmap_cases.cpp
    │   ├── 2.occupancy_of_low_and_high_nibbles.cpp
    │   ├── 3.choosing_sparse_vs_dense_path.cpp
    │   ├── 4.checking_high-half_and_low-half_occupancy_separately.cpp
    │   ├── 5.memory_slot_allocator.cpp
    │   └── 6.gpu-style_active_lane_mask.cpp
    └── gpu/
        ├── 1.low_high_occupancy_bitmap_cuda.cu
        ├── 2.occupancy_of_low_and_high_nibbles_cuda.cu
        ├── 3.choosing_sparse_vs_dense_path_cuda.cu
        ├── 4.checking_high_low_occupancy_cuda.cu
        ├── 5.memory_slot_allocator_cuda.cu
        └── 6.gpu_style_active_lane_mask_cuda.cu
```

## Program map

| # | CPU source | CUDA source | Main idea |
|---:|---|---|---|
| 1 | `src/cpu/1.low_high_occupancy_bitmap_cases.cpp` | `src/gpu/1.low_high_occupancy_bitmap_cuda.cu` | Split a 32-bit lane/bitmap into high-nibble and low-nibble groups with `0xF0F0F0F0` and `0x0F0F0F0F`. |
| 2 | `src/cpu/2.occupancy_of_low_and_high_nibbles.cpp` | `src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu` | Count high/low/total occupancy and classify the bitmap as low, mixed, or high occupancy. |
| 3 | `src/cpu/3.choosing_sparse_vs_dense_path.cpp` | `src/gpu/3.choosing_sparse_vs_dense_path_cuda.cu` | Choose sparse, dense, or mixed execution path based on popcount thresholds. |
| 4 | `src/cpu/4.checking_high-half_and_low-half_occupancy_separately.cpp` | `src/gpu/4.checking_high_low_occupancy_cuda.cu` | Detect regional skew: high region occupied, low region sparse, or high side much larger than low side. |
| 5 | `src/cpu/5.memory_slot_allocator.cpp` | `src/gpu/5.memory_slot_allocator_cuda.cu` | Model 32 allocator slots with a bitmap; derive free slots and first free low/high slot. |
| 6 | `src/cpu/6.gpu-style_active_lane_mask.cpp` | `src/gpu/6.gpu_style_active_lane_mask_cuda.cu` | Treat a 32-bit integer as a GPU warp/lane activity mask; CUDA version also demonstrates `__ballot_sync()`. |

## Quick start: CPU only

```bash
make cpu
make run-cpu
```

Equivalent CMake commands:

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA=OFF
cmake --build build-cpu -j"$(nproc)"
./scripts/run_cpu.sh build-cpu/bin
```

CPU examples require C++20 because the CPU programs use `std::popcount()` from `<bit>`.

## Quick start: CUDA GPU

For the Node1 RTX 5060 Ti / Blackwell environment, use CUDA architecture `120` when your CUDA toolkit supports `sm_120`:

```bash
source ~/.config/cuda-13.3.env  # optional, if you use a custom CUDA 13.3 environment file
make gpu CUDA_ARCH=120
make run-gpu CUDA_ARCH=120
```

Equivalent CMake commands:

```bash
cmake -S . -B build-gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-gpu -j"$(nproc)"
./scripts/run_gpu.sh build-gpu/bin
```

For other NVIDIA GPUs, change `CUDA_ARCH`. Examples:

```bash
make gpu CUDA_ARCH=86   # Ampere class example
make gpu CUDA_ARCH=89   # Ada class example
```

## Why these programs matter

The common operation is:

```cpp
uint32_t high = mask & 0xF0F0F0F0u;
uint32_t low  = mask & 0x0F0F0F0Fu;
```

This looks simple, but it represents a powerful pattern:

1. **Compress state:** 32 boolean facts become one `uint32_t`.
2. **Split state:** masks isolate high/low regions, lane groups, memory groups, tile groups, or queue groups.
3. **Count state:** popcount gives fast occupancy.
4. **Route work:** sparse, dense, or mixed logic can be selected without scanning complex structures.
5. **Locate work:** first-set-bit operations can find free or active slots.
6. **Map to GPU:** CUDA has hardware-friendly intrinsics such as `__popc()`, `__ffs()`, and `__ballot_sync()`.

## CPU vs CUDA concept mapping

| Concept | CPU expression | CUDA expression |
|---|---|---|
| Count 1 bits | `std::popcount(x)` | `__popc(x)` |
| First set bit | loop or compiler builtin | `__ffs(x)` returns 1-based index |
| Split high nibbles | `x & 0xF0F0F0F0u` | same expression inside kernel |
| Split low nibbles | `x & 0x0F0F0F0Fu` | same expression inside kernel |
| Process one case | one CPU function call | one CUDA thread per input mask |
| Warp activity mask | modeled as `uint32_t` | generated by `__ballot_sync()` |
| Print/debug | direct `std::cout` | write result struct on GPU, copy to CPU, print on host |

## Profiling CUDA demos

Build the GPU demos first:

```bash
make gpu CUDA_ARCH=120
```

Then run Nsight Compute collection:

```bash
./scripts/profile_cuda.sh build-gpu/bin profile-results
```

Each CUDA demo is tiny, so profiling is mostly educational. Useful things to inspect:

- kernel launch overhead,
- instruction mix,
- integer/bitwise operations,
- memory-copy overhead relative to kernel work,
- whether the compiler lowers popcount/first-set-bit operations to efficient device instructions.

## Relationship to real workloads

These examples are directly reusable as mental models for larger systems:

- **CCTV / AI camera grid:** each bit can represent whether a tile has motion, object detection, or policy violation.
- **GPU inference preprocessing:** sparse tiles can be skipped; dense tiles can use bulk processing.
- **Memory pools:** each bit can represent one buffer slot, DMA slot, descriptor, or ring entry.
- **Schedulers:** each bit can represent active workers or ready tasks.
- **Network packet rings:** each bit can represent descriptor availability or completion state.
- **Warp-level GPU programming:** lane predicates can be collapsed into a mask using `__ballot_sync()`.

## Source audit note

The uploaded source archive contained one accidental ELF binary named:

```text
src/gpu/memory_slot_allocator_cuda.cu
```

That file has been excluded from this publishable repository. The real CUDA source for that example is:

```text
src/gpu/5.memory_slot_allocator_cuda.cu
```

Run this before publishing:

```bash
./scripts/check_source_tree.sh
```

## Suggested first GitHub push

```bash
git init
git add .
git commit -m "Initial CPU and CUDA bitmap optimization lab"
git branch -M main
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

A detailed publishing checklist is in [`docs/GITHUB_PUBLISHING.md`](docs/GITHUB_PUBLISHING.md).
