# Validation

Validation performed while preparing this publishable repository package.

## Source-tree audit

Command:

```bash
./scripts/check_source_tree.sh
```

Result:

```text
OK: source tree is text-only.
```

The accidental ELF binary from the uploaded archive was excluded from the publishable repository.

## CPU build

Command:

```bash
make cpu
```

Result:

```text
6 CPU executables built successfully.
```

Built targets:

```text
cpu_01_low_high_occupancy_bitmap_cases
cpu_02_occupancy_of_low_and_high_nibbles
cpu_03_choosing_sparse_vs_dense_path
cpu_04_checking_high_half_and_low_half_occupancy_separately
cpu_05_memory_slot_allocator
cpu_06_gpu_style_active_lane_mask
```

## CPU tests

Command:

```bash
ctest --test-dir build-cpu --output-on-failure
```

Result:

```text
100% tests passed, 0 tests failed out of 6
```

## CUDA validation status

CUDA execution was not validated in the packaging sandbox because `nvcc` and an NVIDIA GPU were not available there.

Expected Node1 validation command:

```bash
source ~/.config/cuda-13.3.env
make gpu CUDA_ARCH=120
make run-gpu CUDA_ARCH=120
ctest --test-dir build-gpu --output-on-failure
```
