#include <cuda_runtime.h>   // CUDA runtime API: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary printing
#include <vector>           // CPU-side dynamic arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

// ============================================================================
// CUDA error-checking macro.
//
// CUDA API calls can fail. This macro prints the exact file and line number
// where a CUDA error happens.
// ============================================================================
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__   \
                      << " : " << cudaGetErrorString(err) << std::endl;    \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)


// ============================================================================
// PathKind is the CUDA-friendly equivalent of:
//
// enum class Path {
//     Sparse,
//     Dense,
//     Mixed
// };
//
// For GPU kernels, plain integer-style enums are often simpler for storage,
// printing, and copying back to CPU.
// ============================================================================
enum PathKind {
    PATH_SPARSE = 0,   // Active bits <= 8
    PATH_DENSE  = 1,   // Active bits >= 24
    PATH_MIXED  = 2    // Active bits between 9 and 23
};


// ============================================================================
// Result structure.
//
// One CUDA thread writes one PathResult for one 32-bit occupancy mask.
// ============================================================================
struct PathResult {
    uint32_t mask;              // Original 32-bit occupancy mask

    int active_count;           // Number of active bits in mask

    int selected_path;          // PATH_SPARSE / PATH_DENSE / PATH_MIXED

    int processed_slot_count;   // Number of active slots stored below

    int processed_slots[32];    // Active slot indexes found by the selected path
};


// ============================================================================
// Device helper function.
//
// This is the CUDA equivalent of your CPU choose_path(uint32_t occupancy_mask).
//
// CPU version:
//     int active = std::popcount(occupancy_mask);
//
// CUDA version:
//     int active = __popc(occupancy_mask);
//
// __popc() counts the number of 1 bits in a 32-bit integer.
// ============================================================================
__device__ int choose_path_device(uint32_t occupancy_mask)
{
    // Count active bits in the 32-bit occupancy mask.
    int active = __popc(occupancy_mask);

    // Same rule as your CPU code:
    // If only a few bits are active, sparse processing is better.
    if (active <= 8) {
        return PATH_SPARSE;
    }

    // Same rule as your CPU code:
    // If most bits are active, dense processing is better.
    if (active >= 24) {
        return PATH_DENSE;
    }

    // Anything between sparse and dense is classified as mixed.
    return PATH_MIXED;
}


// ============================================================================
// Sparse path.
//
// Sparse path should avoid scanning all 32 slots when very few bits are active.
//
// Instead of:
//
//     for i in 0..31:
//         if bit i active: process i
//
// It uses:
//
//     while mask has bits:
//         find next set bit
//         clear that bit
//
// This is useful when the occupancy mask has very few active bits.
// ============================================================================
__device__ void process_sparse_device(uint32_t mask, PathResult* out)
{
    // Start with zero processed slots.
    int count = 0;

    // Work on a temporary copy because we will modify it.
    uint32_t remaining = mask;

    // Continue until all active bits have been consumed.
    while (remaining != 0) {

        // __ffs(x) returns 1-based index of the least significant set bit.
        // Example:
        //     remaining = 00001000
        //     __ffs(remaining) = 4
        //
        // We subtract 1 to convert it to a 0-based slot index.
        int slot = __ffs(remaining) - 1;

        // Store active slot index into result.
        out->processed_slots[count] = slot;

        // Increment number of processed active slots.
        count++;

        // Clear the least significant set bit.
        //
        // Example:
        //     remaining      = 00001100
        //     remaining - 1  = 00001011
        //     AND result     = 00001000
        //
        // This removes one active bit per loop iteration.
        remaining = remaining & (remaining - 1);
    }

    // Store how many active slots were processed.
    out->processed_slot_count = count;
}


// ============================================================================
// Dense path.
//
// Dense path scans all 32 slots.
//
// This is acceptable when most slots are active because the loop is predictable
// and the cost of checking inactive slots is small.
// ============================================================================
__device__ void process_dense_device(uint32_t mask, PathResult* out)
{
    // Start with zero active slots recorded.
    int count = 0;

    // Dense path checks all 32 possible bit positions.
    for (int i = 0; i < 32; ++i) {

        // Check whether bit i is active.
        if (mask & (1u << i)) {

            // Store this active slot.
            out->processed_slots[count] = i;

            // Increment active slot count.
            count++;
        }
    }

    // Store how many active slots were processed.
    out->processed_slot_count = count;
}


// ============================================================================
// Mixed path.
//
// Mixed occupancy is neither very sparse nor very dense.
//
// In real kernels, this might use a hybrid strategy.
// For this teaching program, we still record active slots by scanning all bits,
// but we mark the path as PATH_MIXED.
// ============================================================================
__device__ void process_mixed_device(uint32_t mask, PathResult* out)
{
    // Start with zero active slots recorded.
    int count = 0;

    // Scan all 32 slots.
    for (int i = 0; i < 32; ++i) {

        // If bit i is active, record it.
        if (mask & (1u << i)) {
            out->processed_slots[count] = i;
            count++;
        }
    }

    // Store number of active slots found.
    out->processed_slot_count = count;
}


// ============================================================================
// CUDA kernel.
//
// Each CUDA thread processes one occupancy mask.
//
// CPU version:
//     process_tile(low_occupancy);
//     process_tile(high_occupancy);
//
// CUDA version:
//     thread 0 processes masks[0]
//     thread 1 processes masks[1]
//     thread 2 processes masks[2]
//     ...
// ============================================================================
__global__ void process_tile_kernel(
    const uint32_t* masks,   // GPU input array of occupancy masks
    PathResult* results,     // GPU output array
    int n                    // Number of masks
) {
    // Compute global thread index.
    //
    // blockIdx.x  = current block index
    // blockDim.x  = number of threads per block
    // threadIdx.x = thread index inside the block
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check.
    // The last CUDA block may contain more threads than valid data.
    if (idx >= n) {
        return;
    }

    // Load one occupancy mask for this thread.
    uint32_t mask = masks[idx];

    // Count active bits using CUDA device intrinsic.
    int active = __popc(mask);

    // Choose Sparse, Dense, or Mixed path using the same thresholds as CPU code.
    int path = choose_path_device(mask);

    // Store original mask.
    results[idx].mask = mask;

    // Store number of active bits.
    results[idx].active_count = active;

    // Store selected path.
    results[idx].selected_path = path;

    // Initialize output slot count.
    results[idx].processed_slot_count = 0;

    // Initialize slot array to -1 for cleaner CPU-side printing.
    for (int i = 0; i < 32; ++i) {
        results[idx].processed_slots[i] = -1;
    }

    // If sparse, use sparse bit-walking path.
    if (path == PATH_SPARSE) {
        process_sparse_device(mask, &results[idx]);
    }

    // If dense, scan all 32 slots.
    else if (path == PATH_DENSE) {
        process_dense_device(mask, &results[idx]);
    }

    // Otherwise, use mixed fallback.
    else {
        process_mixed_device(mask, &results[idx]);
    }
}


// ============================================================================
// CPU helper function.
//
// Converts path enum value into readable text.
// ============================================================================
const char* path_to_string(int path)
{
    if (path == PATH_SPARSE) {
        return "Sparse";
    }

    if (path == PATH_DENSE) {
        return "Dense";
    }

    return "Mixed";
}


// ============================================================================
// CPU helper function.
//
// Prints one GPU result in a style similar to your original C++ program.
// ============================================================================
void print_result(const PathResult& r, int index)
{
    std::cout << "\n================ MASK " << index << " ================\n";

    std::cout << "mask hex        = 0x"
              << std::hex << std::uppercase << r.mask
              << std::dec << "\n";

    std::cout << "mask bits       = "
              << std::bitset<32>(r.mask) << "\n";

    std::cout << "active bits     = "
              << r.active_count << " / 32\n";

    std::cout << "selected path   = "
              << path_to_string(r.selected_path) << "\n";

    std::cout << "processed slots = ";

    if (r.processed_slot_count == 0) {
        std::cout << "none";
    } else {
        for (int i = 0; i < r.processed_slot_count; ++i) {
            std::cout << r.processed_slots[i];

            if (i + 1 < r.processed_slot_count) {
                std::cout << ", ";
            }
        }
    }

    std::cout << "\n";
}


// ============================================================================
// main() runs on CPU.
//
// CPU responsibilities:
//     1. Prepare test masks.
//     2. Allocate GPU memory.
//     3. Copy input to GPU.
//     4. Launch CUDA kernel.
//     5. Copy result back.
//     6. Print and verify.
// ============================================================================
int main()
{
    // Same two masks as your original C++ code.
    //
    // low_occupancy has only 4 active bits:
    //     0x0000000F = bits 0,1,2,3 active
    //
    // high_occupancy has 28 active bits:
    //     0xFFFFFFF0 = bits 4..31 active
    std::vector<uint32_t> h_masks = {
        0x0000000Fu,   // Sparse path expected
        0xFFFFFFF0u,   // Dense path expected

        // Additional verification masks.
        0x0000FFFFu,   // Mixed path expected: 16 active bits
        0x00000000u,   // Sparse path expected: 0 active bits
        0xFFFFFFFFu,   // Dense path expected: 32 active bits
        0x00FF00FFu    // Mixed path expected: 16 active bits
    };

    // Number of masks.
    int n = static_cast<int>(h_masks.size());

    // CPU-side result storage.
    std::vector<PathResult> h_results(n);

    // GPU input pointer.
    uint32_t* d_masks = nullptr;

    // GPU output pointer.
    PathResult* d_results = nullptr;

    // Input buffer size in bytes.
    size_t input_bytes = n * sizeof(uint32_t);

    // Output buffer size in bytes.
    size_t output_bytes = n * sizeof(PathResult);

    // Allocate GPU memory for input masks.
    CUDA_CHECK(cudaMalloc(&d_masks, input_bytes));

    // Allocate GPU memory for output results.
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // Copy input masks from CPU memory to GPU memory.
    CUDA_CHECK(cudaMemcpy(
        d_masks,
        h_masks.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // Number of CUDA threads per block.
    //
    // 256 is a common default for simple data-parallel kernels.
    int threads_per_block = 256;

    // Compute how many blocks are needed.
    //
    // This is ceiling division:
    //     blocks = ceil(n / threads_per_block)
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    // Launch CUDA kernel.
    //
    // Every thread handles one occupancy mask.
    process_tile_kernel<<<blocks, threads_per_block>>>(
        d_masks,
        d_results,
        n
    );

    // Check whether kernel launch failed.
    CUDA_CHECK(cudaGetLastError());

    // Wait for GPU to finish.
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results from GPU memory back to CPU memory.
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // Print all results on CPU.
    for (int i = 0; i < n; ++i) {
        print_result(h_results[i], i);
    }

    // Free GPU input memory.
    CUDA_CHECK(cudaFree(d_masks));

    // Free GPU output memory.
    CUDA_CHECK(cudaFree(d_results));

    return 0;
}
