#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${1:-build-gpu/bin}"
OUT_DIR="${2:-profile-results}"
mkdir -p "${OUT_DIR}"

GPU_TARGETS=(
  gpu_01_low_high_occupancy_bitmap
  gpu_02_occupancy_of_low_and_high_nibbles
  gpu_03_choosing_sparse_vs_dense_path
  gpu_04_checking_high_low_occupancy
  gpu_05_memory_slot_allocator
  gpu_06_gpu_style_active_lane_mask
)

if ! command -v ncu >/dev/null 2>&1; then
  echo "ncu not found. Install Nsight Compute or add it to PATH." >&2
  exit 1
fi

for target in "${GPU_TARGETS[@]}"; do
  exe="${BIN_DIR}/${target}"
  if [[ ! -x "${exe}" ]]; then
    echo "missing executable: ${exe}" >&2
    exit 1
  fi
  echo "Profiling ${target}"
  ncu --set full --target-processes all \
      --export "${OUT_DIR}/${target}" --force-overwrite \
      "${exe}" > "${OUT_DIR}/${target}.ncu.txt" 2>&1 || {
        echo "ncu failed for ${target}; see ${OUT_DIR}/${target}.ncu.txt" >&2
        exit 1
      }
done
