#include <cuda_runtime.h>   // CUDA runtime APIs: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary display
#include <vector>           // CPU-side input/output arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

// ============================================================================
// CUDA error-checking macro.
//
// Every CUDA API call should be checked while learning/debugging.
// If cudaMalloc/cudaMemcpy/kernel launch fails, this prints the exact reason.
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
// Result structure.
//
// One CUDA thread will analyze one 32-bit mask and fill one HighLowResult.
// CPU will copy this result back and print it.
// ============================================================================
struct HighLowResult {
    uint32_t mask;              // Original input mask

    uint32_t high_region;       // mask & 0xF0F0F0F0
    uint32_t low_region;        // mask & 0x0F0F0F0F

    int high_count;             // Number of active bits in high_region
    int low_count;              // Number of active bits in low_region
    int total_count;            // Number of active bits in full mask

    int high_region_high_occ;   // 1 if high_count >= 12
    int low_region_low_occ;     // 1 if low_count <= 4
    int skewed_to_high;         // 1 if high_count > low_count * 2
};


// ============================================================================
// CUDA kernel.
//
// This is the GPU equivalent of:
//
//     analyze_high_low(mask);
//
// CPU version:
//     one function call analyzes one mask.
//
// CUDA version:
//     one GPU thread analyzes one mask.
// ============================================================================
__global__ void analyze_high_low_kernel(
    const uint32_t* masks,       // GPU input array
    HighLowResult* results,      // GPU output array
    int n                        // Number of masks
) {
    // ------------------------------------------------------------------------
    // Compute unique global thread index.
    //
    // blockIdx.x  = which CUDA block
    // blockDim.x  = threads per block
    // threadIdx.x = thread inside the block
    //
    // Example:
    // thread 0 analyzes masks[0]
    // thread 1 analyzes masks[1]
    // thread 2 analyzes masks[2]
    // ------------------------------------------------------------------------
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ------------------------------------------------------------------------
    // Boundary check.
    //
    // CUDA often launches a rounded-up number of threads.
    // Extra threads must not read/write outside the valid array.
    // ------------------------------------------------------------------------
    if (idx >= n) {
        return;
    }

    // ------------------------------------------------------------------------
    // Load one 32-bit mask from GPU global memory.
    //
    // This is equivalent to the CPU function argument:
    //
    //     void analyze_high_low(uint32_t mask)
    // ------------------------------------------------------------------------
    uint32_t mask = masks[idx];

    // ------------------------------------------------------------------------
    // Same high-region mask from your C++ program.
    //
    // 0xF0F0F0F0 =
    // 11110000 11110000 11110000 11110000
    //
    // It keeps the high nibble of each byte and clears the low nibble.
    // ------------------------------------------------------------------------
    const uint32_t HIGH_MASK = 0xF0F0F0F0u;

    // ------------------------------------------------------------------------
    // Same low-region mask from your C++ program.
    //
    // 0x0F0F0F0F =
    // 00001111 00001111 00001111 00001111
    //
    // It keeps the low nibble of each byte and clears the high nibble.
    // ------------------------------------------------------------------------
    const uint32_t LOW_MASK = 0x0F0F0F0Fu;

    // ------------------------------------------------------------------------
    // Same as:
    //
    //     uint32_t high = mask & 0xF0F0F0F0;
    //
    // This extracts high-region occupancy.
    // ------------------------------------------------------------------------
    uint32_t high = mask & HIGH_MASK;

    // ------------------------------------------------------------------------
    // Same as:
    //
    //     uint32_t low = mask & 0x0F0F0F0F;
    //
    // This extracts low-region occupancy.
    // ------------------------------------------------------------------------
    uint32_t low = mask & LOW_MASK;

    // ------------------------------------------------------------------------
    // CUDA equivalent of std::popcount().
    //
    // CPU C++20:
    //     std::popcount(value)
    //
    // CUDA device code:
    //     __popc(value)
    //
    // __popc counts active 1-bits in a 32-bit integer.
    // ------------------------------------------------------------------------
    int high_count = __popc(high);
    int low_count  = __popc(low);
    int total      = __popc(mask);

    // ------------------------------------------------------------------------
    // Same logic as your CPU code:
    //
    //     if (high_count >= 12)
    //         High region has HIGH occupancy
    //
    // GPU should not print directly here.
    // Instead, it stores 1 or 0 as a result flag.
    // ------------------------------------------------------------------------
    int high_region_high_occ = 0;

    if (high_count >= 12) {
        high_region_high_occ = 1;
    }

    // ------------------------------------------------------------------------
    // Same logic as your CPU code:
    //
    //     if (low_count <= 4)
    //         Low region has LOW occupancy
    // ------------------------------------------------------------------------
    int low_region_low_occ = 0;

    if (low_count <= 4) {
        low_region_low_occ = 1;
    }

    // ------------------------------------------------------------------------
    // Same logic as your CPU code:
    //
    //     if (high_count > low_count * 2)
    //         Occupancy is skewed toward high region
    // ------------------------------------------------------------------------
    int skewed_to_high = 0;

    if (high_count > low_count * 2) {
        skewed_to_high = 1;
    }

    // ------------------------------------------------------------------------
    // Store all computed values into the output result array.
    //
    // CPU will copy this result back and print it cleanly.
    // ------------------------------------------------------------------------
    results[idx].mask = mask;
    results[idx].high_region = high;
    results[idx].low_region = low;
    results[idx].high_count = high_count;
    results[idx].low_count = low_count;
    results[idx].total_count = total;
    results[idx].high_region_high_occ = high_region_high_occ;
    results[idx].low_region_low_occ = low_region_low_occ;
    results[idx].skewed_to_high = skewed_to_high;
}


// ============================================================================
// CPU-side print helper.
//
// std::cout and std::bitset are used on the CPU side.
// Keep formatted printing outside the CUDA kernel.
// ============================================================================
void print_result(const HighLowResult& r, int index)
{
    std::cout << "\n================ MASK " << index << " ================\n";

    std::cout << "mask hex              = 0x"
              << std::hex << std::uppercase << r.mask
              << std::dec << "\n";

    std::cout << "mask bits             = "
              << std::bitset<32>(r.mask) << "\n";

    std::cout << "high mask             = "
              << std::bitset<32>(0xF0F0F0F0u) << "\n";

    std::cout << "high region bits      = "
              << std::bitset<32>(r.high_region) << "\n";

    std::cout << "low mask              = "
              << std::bitset<32>(0x0F0F0F0Fu) << "\n";

    std::cout << "low region bits       = "
              << std::bitset<32>(r.low_region) << "\n";

    std::cout << "high_count            = "
              << r.high_count << "\n";

    std::cout << "low_count             = "
              << r.low_count << "\n";

    std::cout << "total_count           = "
              << r.total_count << " / 32\n";

    if (r.high_region_high_occ) {
        std::cout << "High region has HIGH occupancy\n";
    }

    if (r.low_region_low_occ) {
        std::cout << "Low region has LOW occupancy\n";
    }

    if (r.skewed_to_high) {
        std::cout << "Occupancy is skewed toward high region\n";
    }

    if (!r.high_region_high_occ &&
        !r.low_region_low_occ &&
        !r.skewed_to_high) {
        std::cout << "No special high/low occupancy condition triggered\n";
    }
}


// ============================================================================
// main() runs on CPU.
//
// CPU responsibilities:
//     1. Prepare input masks.
//     2. Allocate GPU memory.
//     3. Copy input masks to GPU.
//     4. Launch CUDA kernel.
//     5. Copy results back to CPU.
//     6. Print results for verification.
// ============================================================================
int main()
{
    // ------------------------------------------------------------------------
    // First mask is the same as your attached C++ program:
    //
    //     uint32_t mask = 0xF0F0F00F;
    //
    // Binary:
    //     11110000 11110000 11110000 00001111
    //
    // Expected:
    //     high_count = 12
    //     low_count  = 4
    //     high region has HIGH occupancy
    //     low region has LOW occupancy
    //     skewed toward high region
    // ------------------------------------------------------------------------
    std::vector<uint32_t> h_masks = {
        0xF0F0F00Fu,   // Same as your original test case
        0xABCD1234u,   // Mixed high/low pattern
        0x0000000Fu,   // Low region only
        0xF0F0F0F0u,   // High region only
        0xFFFFFFFFu,   // Fully occupied
        0x00000000u    // Empty
    };

    // ------------------------------------------------------------------------
    // Number of masks to analyze.
    // ------------------------------------------------------------------------
    int n = static_cast<int>(h_masks.size());

    // ------------------------------------------------------------------------
    // CPU output buffer.
    // GPU results will be copied back here.
    // ------------------------------------------------------------------------
    std::vector<HighLowResult> h_results(n);

    // ------------------------------------------------------------------------
    // GPU pointers.
    // d_masks   = device input array
    // d_results = device output array
    // ------------------------------------------------------------------------
    uint32_t* d_masks = nullptr;
    HighLowResult* d_results = nullptr;

    // ------------------------------------------------------------------------
    // Calculate input and output buffer sizes.
    // ------------------------------------------------------------------------
    size_t input_bytes = n * sizeof(uint32_t);
    size_t output_bytes = n * sizeof(HighLowResult);

    // ------------------------------------------------------------------------
    // Allocate GPU memory for input masks.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMalloc(&d_masks, input_bytes));

    // ------------------------------------------------------------------------
    // Allocate GPU memory for output results.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // ------------------------------------------------------------------------
    // Copy input masks from CPU memory to GPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(
        d_masks,
        h_masks.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // ------------------------------------------------------------------------
    // CUDA launch configuration.
    //
    // 256 threads per block is a normal starting point.
    // For only 6 masks this is more than needed, but the structure scales.
    // ------------------------------------------------------------------------
    int threads_per_block = 256;

    // ------------------------------------------------------------------------
    // Calculate number of blocks using ceiling division.
    //
    // blocks = ceil(n / threads_per_block)
    // ------------------------------------------------------------------------
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    // ------------------------------------------------------------------------
    // Launch CUDA kernel.
    //
    // One CUDA thread analyzes one 32-bit occupancy mask.
    // ------------------------------------------------------------------------
    analyze_high_low_kernel<<<blocks, threads_per_block>>>(
        d_masks,
        d_results,
        n
    );

    // ------------------------------------------------------------------------
    // Check kernel launch errors.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaGetLastError());

    // ------------------------------------------------------------------------
    // Wait for kernel completion.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaDeviceSynchronize());

    // ------------------------------------------------------------------------
    // Copy GPU results back to CPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // ------------------------------------------------------------------------
    // Print all results for verification.
    // ------------------------------------------------------------------------
    for (int i = 0; i < n; ++i) {
        print_result(h_results[i], i);
    }

    // ------------------------------------------------------------------------
    // Free GPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaFree(d_masks));
    CUDA_CHECK(cudaFree(d_results));

    return 0;
}
