#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${1:-build-gpu/bin}"

GPU_TARGETS=(
  gpu_01_low_high_occupancy_bitmap
  gpu_02_occupancy_of_low_and_high_nibbles
  gpu_03_choosing_sparse_vs_dense_path
  gpu_04_checking_high_low_occupancy
  gpu_05_memory_slot_allocator
  gpu_06_gpu_style_active_lane_mask
)

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "warning: nvidia-smi not found; CUDA executables may fail if no GPU/driver is available" >&2
else
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader || true
fi

for target in "${GPU_TARGETS[@]}"; do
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
