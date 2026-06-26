# CPU_GPU_OPTIMIZATION.md

This document explains the complete optimization concept behind every program in this repository.

The code is not trying to benchmark a large workload. It is teaching a systems pattern: encode many boolean states inside a compact integer and then use bitwise operations to make fast decisions.

## 1. Core data model: one bitmap, 32 states

A `uint32_t` contains 32 bits:

```text
bit 31 ... bit 2 bit 1 bit 0
```

Each bit can represent one state:

- one GPU lane active or inactive,
- one allocator slot occupied or free,
- one image tile containing motion or not,
- one descriptor ring entry used or unused,
- one task ready or idle,
- one object-detection grid cell active or empty.

Example:

```cpp
uint32_t mask = 0xABCD1234u;
```

Binary layout:

```text
10101011 11001101 00010010 00110100
```

A single integer now carries 32 compact yes/no facts.

## 2. High-nibble and low-nibble masks

The two recurring masks are:

```cpp
const uint32_t HIGH_MASK = 0xF0F0F0F0u;
const uint32_t LOW_MASK  = 0x0F0F0F0Fu;
```

In binary:

```text
HIGH_MASK = 11110000 11110000 11110000 11110000
LOW_MASK  = 00001111 00001111 00001111 00001111
```

Applying them:

```cpp
uint32_t high = mask & HIGH_MASK;
uint32_t low  = mask & LOW_MASK;
```

This splits every byte into upper and lower groups:

```text
input byte = ABCD-style byte group
high part  = upper 4 bits of each byte
low part   = lower 4 bits of each byte
```

Why this matters:

- high group could mean expensive memory region,
- low group could mean cheaper memory region,
- high group could mean upper image tiles,
- low group could mean lower image tiles,
- high group could mean lanes with more expensive work,
- low group could mean lanes with simpler work.

The physical meaning is decided by the system. The bit trick stays the same.

## 3. Counting occupancy

CPU uses C++20:

```cpp
int active = std::popcount(mask);
```

CUDA uses a device intrinsic:

```cpp
int active = __popc(mask);
```

Both answer the same question:

> How many bits are set to 1?

That gives immediate occupancy information without scanning an array of 32 booleans.

## 4. Choosing sparse, dense, or mixed path

The repository uses this threshold pattern:

```cpp
if (active <= 8) {
    sparse path
} else if (active >= 24) {
    dense path
} else {
    mixed path
}
```

This is a real optimization decision pattern:

- **Sparse path:** few active items; process only set bits.
- **Dense path:** many active items; process the whole group because most lanes/slots are active.
- **Mixed path:** neither clearly sparse nor dense; use a balanced fallback.

This kind of branch is common in sparse matrix kernels, tiled image processing, GPU work queues, and event systems.

## 5. Program 1: Low/high occupancy bitmap split

### CPU file

```text
src/cpu/1.low_high_occupancy_bitmap_cases.cpp
```

### CUDA file

```text
src/gpu/1.low_high_occupancy_bitmap_cuda.cu
```

### What it does

The CPU version starts with:

```cpp
uint32_t lane = 0xABCD1234;
uint32_t high_nibbles = lane & 0xF0F0F0F0;
uint32_t low_nibbles  = lane & 0x0F0F0F0F;
```

For `0xABCD1234`:

```text
lane hex      = AB CD 12 34
high result   = A0 C0 10 30
low result    = 0B 0D 02 04
```

### CPU execution model

One `main()` function processes one sample value and prints binary output with `std::bitset<32>`.

### CUDA execution model

The CUDA version processes multiple input masks:

```cpp
0xABCD1234u
0xF0F0F0F0u
0x0F0F0F0Fu
0xFFFFFFFFu
0x00000000u
0x12345678u
0xAAAAAAAAu
0x55555555u
```

One CUDA thread handles one input value:

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Each thread writes a `NibbleResult` structure containing:

- original lane,
- high-nibble result,
- low-nibble result,
- high bit count,
- low bit count,
- total bit count.

The kernel does not print. It writes data to device memory. The host copies the result back and prints it.

### Optimization lesson

The split is branch-free and data-parallel. It maps naturally to GPU because each thread can apply the same bit operations to a different mask.

## 6. Program 2: Occupancy of low and high nibbles

### CPU file

```text
src/cpu/2.occupancy_of_low_and_high_nibbles.cpp
```

### CUDA file

```text
src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu
```

### What it does

This program builds on Program 1. It computes:

```cpp
high_occupied = lane & 0xF0F0F0F0;
low_occupied  = lane & 0x0F0F0F0F;

high_count = popcount(high_occupied);
low_count  = popcount(low_occupied);
total      = popcount(lane);
```

Then it classifies total occupancy:

```cpp
if (total <= 8)       LOW
else if (total >= 24) HIGH
else                  MIXED
```

It also classifies balance:

```cpp
if (high_count > low_count)      HIGH_MORE
else if (low_count > high_count) LOW_MORE
else                             BALANCED
```

### CPU test inputs

```cpp
0xF0F00000  // high side mostly occupied
0x00000F0F  // low side mostly occupied
0xFFFFFFFF  // full occupied
0x00000003  // very low occupied
```

### CUDA execution model

The CUDA version mirrors the CPU logic, but stores numeric enum values in a result struct:

```cpp
enum OccupancyClass { OCC_LOW, OCC_MIXED, OCC_HIGH };
enum NibbleBalance  { HIGH_MORE, LOW_MORE, BALANCED };
```

The CPU host converts those numeric values into readable text after copying results back.

### Optimization lesson

Counting set bits is a cheap way to decide whether the next stage should skip work, expand work, or use a fallback.

## 7. Program 3: Choosing sparse vs dense path

### CPU file

```text
src/cpu/3.choosing_sparse_vs_dense_path.cpp
```

### CUDA file

```text
src/gpu/3.choosing_sparse_vs_dense_path_cuda.cu
```

### What it does

The key function is:

```cpp
Path choose_path(uint32_t occupancy_mask)
{
    int active = popcount(occupancy_mask);

    if (active <= 8)  return Sparse;
    if (active >= 24) return Dense;
    return Mixed;
}
```

### Sparse path

Sparse path processes only active slots:

```cpp
for (int i = 0; i < 32; ++i) {
    if (mask & (1U << i)) {
        process active slot i;
    }
}
```

The CUDA sparse path improves this by using `__ffs()`:

```cpp
int slot = __ffs(remaining) - 1;
remaining &= remaining - 1;
```

This jumps from one set bit to the next instead of checking all 32 positions.

### Dense path

Dense path assumes most slots are active and can process the group in a regular loop.

### Mixed path

Mixed path stores summary information and leaves room for a more advanced policy.

### CUDA test inputs

```cpp
0x0000000F  // sparse
0xFFFFFFF0  // dense
0x0000FFFF  // mixed
0x00000000  // sparse
0xFFFFFFFF  // dense
0x00FF00FF  // mixed
```

### Optimization lesson

The fastest algorithm can depend on occupancy. A sparse scan is good for few set bits. A dense scan is often better when most bits are set. The optimized program chooses the path from the bitmap.

## 8. Program 4: Checking high-half and low-half occupancy separately

### CPU file

```text
src/cpu/4.checking_high-half_and_low-half_occupancy_separately.cpp
```

### CUDA file

```text
src/gpu/4.checking_high_low_occupancy_cuda.cu
```

### What it does

This program does not only ask “how many active bits exist?” It asks “where are they?”

Rules:

```cpp
if (high_count >= 12) {
    high region has high occupancy;
}

if (low_count <= 4) {
    low region has low occupancy;
}

if (high_count > low_count * 2) {
    occupancy is skewed toward high region;
}
```

### CUDA test inputs

```cpp
0xF0F0F00F
0xABCD1234
0x0000000F
0xF0F0F0F0
0xFFFFFFFF
0x00000000
```

### Optimization lesson

Total occupancy can hide skew. Two masks can have the same number of active bits but very different memory, lane, or tile distribution. Regional occupancy is useful when one region is more expensive, slower, hotter, or more important.

## 9. Program 5: Memory slot allocator

### CPU file

```text
src/cpu/5.memory_slot_allocator.cpp
```

### CUDA file

```text
src/gpu/5.memory_slot_allocator_cuda.cu
```

### What it does

This program treats a 32-bit word as 32 memory slots:

```text
1 = occupied
0 = free
```

Starting from:

```cpp
uint32_t occupied = 0xF0F0000F;
```

Free slots are:

```cpp
uint32_t free_all = ~occupied;
```

Free low slots:

```cpp
uint32_t free_low = (~occupied) & 0x0F0F0F0F;
```

Free high slots:

```cpp
uint32_t free_high = (~occupied) & 0xF0F0F0F0;
```

The CUDA version also finds the first free low/high slot:

```cpp
first_free_low_slot = __ffs(static_cast<int>(free_low)) - 1;
first_free_high_slot = __ffs(static_cast<int>(free_high)) - 1;
```

`__ffs()` returns a 1-based index. Subtracting 1 converts it to a normal 0-based bit index.

### CUDA test inputs

```cpp
0xF0F0000F  // original program
0xFFFFFFFF  // all occupied
0x00000000  // all free
0x0F0F0F0F  // low occupied, high free
0xF0F0F0F0  // high occupied, low free
0xAAAA5555  // mixed allocator pattern
```

### Optimization lesson

A bitmap allocator can answer capacity questions cheaply:

- Is there any free low slot?
- Are all high slots occupied?
- What is the first free slot?
- Should allocation prefer low or high region?

This pattern appears in memory pools, DMA buffers, descriptor tables, packet rings, and GPU work queues.

## 10. Program 6: GPU-style active lane mask

### CPU file

```text
src/cpu/6.gpu-style_active_lane_mask.cpp
```

### CUDA file

```text
src/gpu/6.gpu_style_active_lane_mask_cuda.cu
```

### What it does

A 32-bit value can represent a 32-lane GPU warp:

```text
bit 0  = lane 0 active
bit 1  = lane 1 active
...
bit 31 = lane 31 active
```

The CPU example analyzes:

```cpp
uint32_t active_lanes = 0xFF00F00F;
```

Then splits it:

```cpp
upper_group = active_lanes & 0xF0F0F0F0;
lower_group = active_lanes & 0x0F0F0F0F;
```

### CUDA direct mask analysis

The CUDA direct kernel analyzes input masks exactly like the CPU version. One CUDA thread processes one mask.

### CUDA warp ballot demo

The CUDA file also includes a real warp-level concept:

```cpp
uint32_t ballot_mask = __ballot_sync(0xFFFFFFFFu, lane_is_active);
```

`__ballot_sync()` collects a predicate from all 32 lanes in a warp and returns a 32-bit mask. That is how GPU lane activity can become a bitmap naturally.

### CUDA test inputs

```cpp
0xFF00F00F  // original example
0xF0F0F0F0  // upper groups only
0x0F0F0F0F  // lower groups only
0xFFFFFFFF  // all lanes active
0x00000000  // no lanes active
0x0000000F  // only lanes 0..3 active
0xFFFF0000  // upper half active
```

### Optimization lesson

This bridges CPU bitmap thinking and actual GPU warp behavior. In real CUDA kernels, a warp can generate masks dynamically from predicates, and those masks can drive compaction, voting, branching, skipping, or cooperative work distribution.

## 11. CPU to GPU design pattern

The CPU examples usually follow this flow:

```text
single mask or small set of masks
        ↓
bitwise AND with high/low masks
        ↓
std::popcount()
        ↓
print classification directly
```

The CUDA examples follow this flow:

```text
host vector of masks
        ↓
cudaMalloc input/output buffers
        ↓
cudaMemcpy host → device
        ↓
one CUDA thread per mask
        ↓
__popc / __ffs / __ballot_sync inside device code
        ↓
write result structures to device memory
        ↓
cudaMemcpy device → host
        ↓
CPU prints readable analysis
```

This is a correct teaching pattern because device kernels should avoid heavy printing and should instead produce structured results.

## 12. How to apply these ideas to a CCTV / AI camera project

For an AI camera pipeline, a 32-bit bitmap can represent a tile grid or event group.

Example mapping:

```text
bit 0  = tile 0 has motion
bit 1  = tile 1 has motion
...
bit 31 = tile 31 has motion
```

Then:

```cpp
int active_tiles = popcount(tile_mask);
```

Routing:

```text
active_tiles <= 8   → sparse path: only crop/infer active tiles
active_tiles >= 24  → dense path: run full-frame or batched inference
otherwise           → mixed path: use region grouping
```

Allocator mapping:

```text
bit 0  = clip buffer 0 occupied
bit 1  = clip buffer 1 occupied
...
bit 31 = clip buffer 31 occupied
```

Then:

```cpp
free_slots = ~occupied;
first_free = first_set_bit(free_slots);
```

GPU warp mapping:

```text
lane predicate = this pixel/tile/object candidate is active
ballot mask    = compact 32-lane activity summary
```

This is useful when deciding whether a warp should continue expensive processing or exit early.

## 13. Performance notes

These demos are small. The important performance lesson is not wall-clock time; it is instruction-level design.

Good patterns demonstrated:

- compact state representation,
- branch-free masking,
- hardware-supported popcount,
- first-set-bit search,
- occupancy-based path selection,
- host/device separation of compute and printing,
- one-thread-per-mask data parallelism,
- real warp predicate collection through `__ballot_sync()`.

Limits of the current demos:

- datasets are intentionally tiny,
- results are printed, so runtime is dominated by console I/O,
- no large benchmark loop is included,
- no pinned memory or stream overlap is used,
- no production allocator is implemented.

Suggested next extensions:

1. Add large random mask arrays and benchmark throughput.
2. Compare dense loop vs `remaining &= remaining - 1` sparse iteration.
3. Add CPU SIMD versions using compiler intrinsics.
4. Add CUDA timing with `cudaEvent_t`.
5. Add Nsight Compute metric snapshots.
6. Integrate tile occupancy masks from camera frames.
7. Add correctness tests that compare CPU and CUDA outputs for the same generated masks.
