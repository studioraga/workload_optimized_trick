# Program Index

This index gives a quick technical summary of every program.

## CPU programs

### 1. `src/cpu/1.low_high_occupancy_bitmap_cases.cpp`

Purpose: show the base mask split.

Input:

```cpp
uint32_t lane = 0xABCD1234;
```

Operations:

```cpp
high_nibbles = lane & 0xF0F0F0F0;
low_nibbles  = lane & 0x0F0F0F0F;
```

Result:

```text
high = 0xA0C01030
low  = 0x0B0D0204
```

Use case: split packed state into high/low groups.

### 2. `src/cpu/2.occupancy_of_low_and_high_nibbles.cpp`

Purpose: classify occupancy level and high/low balance.

Important API:

```cpp
std::popcount(x)
```

Rules:

```text
total <= 8   → LOW
total >= 24  → HIGH
otherwise    → MIXED
```

Use case: decide whether a tile/group/lane set is lightly loaded, heavily loaded, or mixed.

### 3. `src/cpu/3.choosing_sparse_vs_dense_path.cpp`

Purpose: choose a processing strategy from occupancy.

Rules:

```text
active <= 8   → sparse path
active >= 24  → dense path
otherwise     → mixed path
```

Use case: sparse matrix kernels, image-tile processing, object detection grids, queue scheduling.

### 4. `src/cpu/4.checking_high-half_and_low-half_occupancy_separately.cpp`

Purpose: detect where occupancy is concentrated.

Rules:

```text
high_count >= 12          → high region high occupancy
low_count <= 4            → low region low occupancy
high_count > low_count*2  → skewed toward high region
```

Use case: regional workload imbalance detection.

### 5. `src/cpu/5.memory_slot_allocator.cpp`

Purpose: treat bits as memory slots.

Rules:

```cpp
free_low  = (~occupied) & 0x0F0F0F0F;
free_high = (~occupied) & 0xF0F0F0F0;
```

Use case: memory pools, DMA buffers, descriptor rings, GPU work queues.

### 6. `src/cpu/6.gpu-style_active_lane_mask.cpp`

Purpose: model 32 GPU lanes with a CPU-side `uint32_t`.

Input:

```cpp
uint32_t active_lanes = 0xFF00F00F;
```

Use case: understand GPU warp lane activity before writing CUDA kernels.

## CUDA programs

### 1. `src/gpu/1.low_high_occupancy_bitmap_cuda.cu`

Purpose: one CUDA thread splits one mask into high and low nibbles.

CUDA concepts:

- `cudaMalloc`
- `cudaMemcpy`
- kernel launch
- `__popc()`
- result struct copied back to host

### 2. `src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu`

Purpose: GPU version of occupancy classification.

CUDA concepts:

- enum-style numeric results from device code,
- host-side string conversion,
- one result struct per input lane.

### 3. `src/gpu/3.choosing_sparse_vs_dense_path_cuda.cu`

Purpose: GPU version of sparse/dense/mixed route selection.

CUDA concepts:

- `__popc()` for occupancy,
- `__ffs()` for sparse set-bit iteration,
- device helper functions,
- path-specific result recording.

### 4. `src/gpu/4.checking_high_low_occupancy_cuda.cu`

Purpose: GPU version of high/low regional skew detection.

CUDA concepts:

- one CUDA thread per mask,
- branch flags stored as integers,
- host-side explanation of GPU-computed conditions.

### 5. `src/gpu/5.memory_slot_allocator_cuda.cu`

Purpose: GPU version of bitmap allocator analysis.

CUDA concepts:

- invert occupied mask to produce free mask,
- mask free low/high slots,
- use `__ffs()` to locate first free slot,
- report slot-capacity flags.

### 6. `src/gpu/6.gpu_style_active_lane_mask_cuda.cu`

Purpose: analyze active-lane masks and demonstrate real warp ballot generation.

CUDA concepts:

- direct active-lane mask analysis,
- `__ballot_sync()` to collect a predicate from a 32-lane warp,
- warp lane ID with `threadIdx.x & 31`,
- host-side printing of warp-generated mask.

## Learning sequence

Recommended order:

1. Run CPU program 1 to understand the masks.
2. Run CPU program 2 to understand popcount-based classification.
3. Run CPU program 3 to understand algorithm routing.
4. Run CPU program 5 to understand allocator-style bitmaps.
5. Run CUDA program 1 to understand host/device memory flow.
6. Run CUDA program 3 to understand `__popc()` + `__ffs()` in device code.
7. Run CUDA program 6 to connect manual masks with real warp ballots.
