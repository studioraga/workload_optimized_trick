#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${1:-build-cpu/bin}"

CPU_TARGETS=(
  cpu_01_low_high_occupancy_bitmap_cases
  cpu_02_occupancy_of_low_and_high_nibbles
  cpu_03_choosing_sparse_vs_dense_path
  cpu_04_checking_high_half_and_low_half_occupancy_separately
  cpu_05_memory_slot_allocator
  cpu_06_gpu_style_active_lane_mask
)

for target in "${CPU_TARGETS[@]}"; do
  exe="${BIN_DIR}/${target}"
  if [[ ! -x "${exe}" ]]; then
    echo "missing executable: ${exe}" >&2
    exit 1
  fi
  echo
  echo "================================================================"
  echo "RUN: ${target}"
  echo "================================================================"
  "${exe}"
done
