# Source Audit

This audit was produced from the uploaded archive `workload_optimized_trick.tar.gz`.

## Files found in the uploaded archive

```text
src/cpu/1.low_high_occupancy_bitmap_cases.cpp
src/cpu/2.occupancy_of_low_and_high_nibbles.cpp
src/cpu/3.choosing_sparse_vs_dense_path.cpp
src/cpu/4.checking_high-half_and_low-half_occupancy_separately.cpp
src/cpu/5.memory_slot_allocator.cpp
src/cpu/6.gpu-style_active_lane_mask.cpp
src/gpu/1.low_high_occupancy_bitmap_cuda.cu
src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu
src/gpu/3.choosing_sparse_vs_dense_path_cuda.cu
src/gpu/4.checking_high_low_occupancy_cuda.cu
src/gpu/5.memory_slot_allocator_cuda.cu
src/gpu/6.gpu_style_active_lane_mask_cuda.cu
src/gpu/memory_slot_allocator_cuda.cu
```

## Important issue found

The file below was not CUDA source text:

```text
src/gpu/memory_slot_allocator_cuda.cu
```

It was detected as an ELF 64-bit Linux executable, despite the `.cu` extension.

Action taken for the publishable repository:

- excluded `src/gpu/memory_slot_allocator_cuda.cu`,
- retained the real text CUDA source `src/gpu/5.memory_slot_allocator_cuda.cu`,
- added `.gitignore` rule to prevent the accidental binary path from being committed,
- added `scripts/check_source_tree.sh` to catch future binaries under `src/`.

## Source groups

### CPU group

The CPU group is C++ source and should be compiled with C++20 because several files use:

```cpp
#include <bit>
std::popcount(...)
```

### CUDA group

The CUDA group is C++/CUDA source and uses:

```cpp
__popc(...)
__ffs(...)
__ballot_sync(...)
cudaMalloc(...)
cudaMemcpy(...)
cudaDeviceSynchronize()
```

The CUDA programs are educational kernels that process small arrays of `uint32_t` masks.

## Publish readiness checklist

Before GitHub push:

```bash
./scripts/check_source_tree.sh
make cpu
make run-cpu
```

On a CUDA machine:

```bash
source ~/.config/cuda-13.3.env
make gpu CUDA_ARCH=120
make run-gpu CUDA_ARCH=120
```

Check repository status:

```bash
git status --short
```

No generated build directory, profiler report, log, or binary should be staged.
