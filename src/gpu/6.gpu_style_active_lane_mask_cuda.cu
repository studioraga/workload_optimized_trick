#include <cuda_runtime.h>   // CUDA runtime APIs: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary printing
#include <vector>           // CPU-side test arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

// ============================================================================
// CUDA error checking macro.
//
// Every CUDA API call should be checked while learning/debugging.
// If cudaMalloc, cudaMemcpy, or kernel launch fails, this prints a useful error.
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
// One CUDA thread analyzes one 32-bit active-lane mask and writes one result.
// ============================================================================
struct LaneMaskResult {
    uint32_t active_lanes;       // Original 32-bit active-lane mask

    uint32_t upper_group;        // active_lanes & 0xF0F0F0F0
    uint32_t lower_group;        // active_lanes & 0x0F0F0F0F

    int upper_active;            // Number of active bits in upper_group
    int lower_active;            // Number of active bits in lower_group
    int total_active;            // Number of active bits in active_lanes

    int upper_high_activity;     // 1 if upper_active >= 12
    int lower_low_activity;      // 1 if lower_active <= 4
    int balanced_activity;       // 1 if upper_active == lower_active
    int skewed_to_upper;         // 1 if upper_active > lower_active
    int skewed_to_lower;         // 1 if lower_active > upper_active
};


// ============================================================================
// Device helper function.
//
// This is the CUDA equivalent of your CPU-side active-lane analysis logic.
// It does not print. It fills a result structure.
// ============================================================================
__device__ void analyze_one_lane_mask(
    uint32_t active_lanes,
    LaneMaskResult* out
) {
    // ------------------------------------------------------------------------
    // Same upper-group mask used in your C++ program.
    //
    // 0xF0F0F0F0 =
    // 11110000 11110000 11110000 11110000
    //
    // This keeps the upper nibble of every byte.
    // ------------------------------------------------------------------------
    const uint32_t UPPER_MASK = 0xF0F0F0F0u;

    // ------------------------------------------------------------------------
    // Same lower-group mask used in your C++ program.
    //
    // 0x0F0F0F0F =
    // 00001111 00001111 00001111 00001111
    //
    // This keeps the lower nibble of every byte.
    // ------------------------------------------------------------------------
    const uint32_t LOWER_MASK = 0x0F0F0F0Fu;

    // ------------------------------------------------------------------------
    // Same logic as your C++ code:
    //
    //     uint32_t upper_group = active_lanes & 0xF0F0F0F0;
    //
    // This extracts active lanes from the upper lane groups.
    // ------------------------------------------------------------------------
    uint32_t upper_group = active_lanes & UPPER_MASK;

    // ------------------------------------------------------------------------
    // Same logic as your C++ code:
    //
    //     uint32_t lower_group = active_lanes & 0x0F0F0F0F;
    //
    // This extracts active lanes from the lower lane groups.
    // ------------------------------------------------------------------------
    uint32_t lower_group = active_lanes & LOWER_MASK;

    // ------------------------------------------------------------------------
    // CUDA equivalent of std::popcount().
    //
    // CPU C++20:
    //     std::popcount(x)
    //
    // CUDA device code:
    //     __popc(x)
    //
    // __popc counts number of 1 bits in a 32-bit integer.
    // ------------------------------------------------------------------------
    int upper_active = __popc(upper_group);
    int lower_active = __popc(lower_group);
    int total_active = __popc(active_lanes);

    // ------------------------------------------------------------------------
    // Same rule as your CPU code:
    //
    //     if (upper_active >= 12)
    //         Upper lane groups have high activity
    //
    // GPU stores the condition as 1 or 0.
    // ------------------------------------------------------------------------
    int upper_high_activity = 0;

    if (upper_active >= 12) {
        upper_high_activity = 1;
    }

    // ------------------------------------------------------------------------
    // Same rule as your CPU code:
    //
    //     if (lower_active <= 4)
    //         Lower lane groups have low activity
    //
    // GPU stores the condition as 1 or 0.
    // ------------------------------------------------------------------------
    int lower_low_activity = 0;

    if (lower_active <= 4) {
        lower_low_activity = 1;
    }

    // ------------------------------------------------------------------------
    // Extra diagnostic flags.
    //
    // These help you understand whether activity is balanced or skewed.
    // ------------------------------------------------------------------------
    int balanced_activity = 0;
    int skewed_to_upper = 0;
    int skewed_to_lower = 0;

    if (upper_active == lower_active) {
        balanced_activity = 1;
    } else if (upper_active > lower_active) {
        skewed_to_upper = 1;
    } else {
        skewed_to_lower = 1;
    }

    // ------------------------------------------------------------------------
    // Store all values into output structure.
    // CPU will copy this back and print it.
    // ------------------------------------------------------------------------
    out->active_lanes = active_lanes;
    out->upper_group = upper_group;
    out->lower_group = lower_group;
    out->upper_active = upper_active;
    out->lower_active = lower_active;
    out->total_active = total_active;
    out->upper_high_activity = upper_high_activity;
    out->lower_low_activity = lower_low_activity;
    out->balanced_activity = balanced_activity;
    out->skewed_to_upper = skewed_to_upper;
    out->skewed_to_lower = skewed_to_lower;
}


// ============================================================================
// Kernel 1: Direct bitmap-analysis kernel.
//
// This is the closest CUDA equivalent of your original C++ program.
//
// CPU version:
//     uint32_t active_lanes = 0xFF00F00F;
//     analyze active_lanes;
//
// CUDA version:
//     thread 0 analyzes masks[0]
//     thread 1 analyzes masks[1]
//     thread 2 analyzes masks[2]
//     ...
// ============================================================================
__global__ void analyze_active_lane_masks_kernel(
    const uint32_t* masks,
    LaneMaskResult* results,
    int n
) {
    // ------------------------------------------------------------------------
    // Compute global CUDA thread index.
    // ------------------------------------------------------------------------
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ------------------------------------------------------------------------
    // Boundary check.
    // Extra CUDA threads must not touch invalid memory.
    // ------------------------------------------------------------------------
    if (idx >= n) {
        return;
    }

    // ------------------------------------------------------------------------
    // Load one active-lane mask from GPU memory.
    // ------------------------------------------------------------------------
    uint32_t active_lanes = masks[idx];

    // ------------------------------------------------------------------------
    // Analyze this mask and write result.
    // ------------------------------------------------------------------------
    analyze_one_lane_mask(active_lanes, &results[idx]);
}


// ============================================================================
// Kernel 2: Real CUDA warp-ballot demo.
//
// This kernel shows how a GPU can naturally generate a 32-bit lane mask.
//
// __ballot_sync() collects a yes/no predicate from every lane in a warp.
// The result is a 32-bit mask:
//
//     bit 0  = predicate result from lane 0
//     bit 1  = predicate result from lane 1
//     ...
//     bit 31 = predicate result from lane 31
//
// This is the real CUDA concept behind active-lane masks.
// ============================================================================
__global__ void warp_ballot_demo_kernel(
    LaneMaskResult* result
) {
    // ------------------------------------------------------------------------
    // Lane ID inside the warp.
    //
    // CUDA warp size is 32.
    // threadIdx.x & 31 gives lane index from 0 to 31.
    // ------------------------------------------------------------------------
    int lane_id = threadIdx.x & 31;

    // ------------------------------------------------------------------------
    // Reference mask from your original C++ program:
    //
    //     active_lanes = 0xFF00F00F
    //
    // Each thread checks whether its lane bit is set in this reference mask.
    // ------------------------------------------------------------------------
    uint32_t reference_mask = 0xFF00F00Fu;

    // ------------------------------------------------------------------------
    // Predicate is true if this lane should be considered active.
    //
    // Example:
    //     lane 0 checks bit 0
    //     lane 1 checks bit 1
    //     lane 31 checks bit 31
    // ------------------------------------------------------------------------
    bool lane_is_active = (reference_mask & (1u << lane_id)) != 0;

    // ------------------------------------------------------------------------
    // __ballot_sync creates a 32-bit mask from all lane predicates.
    //
    // 0xFFFFFFFFu means all lanes in the warp participate.
    //
    // If lane_is_active is true for lane i,
    // then bit i in ballot_mask becomes 1.
    // ------------------------------------------------------------------------
    uint32_t ballot_mask = __ballot_sync(0xFFFFFFFFu, lane_is_active);

    // ------------------------------------------------------------------------
    // Only one lane writes the final result.
    //
    // All lanes compute the same ballot_mask, so lane 0 can store it.
    // ------------------------------------------------------------------------
    if (lane_id == 0) {
        analyze_one_lane_mask(ballot_mask, result);
    }
}


// ============================================================================
// CPU helper: print one result clearly.
// std::bitset and std::cout stay on CPU side.
// ============================================================================
void print_result(const LaneMaskResult& r, const char* title)
{
    std::cout << "\n================ " << title << " ================\n";

    std::cout << "active lanes      : "
              << std::bitset<32>(r.active_lanes) << "\n";

    std::cout << "upper mask        : "
              << std::bitset<32>(0xF0F0F0F0u) << "\n";

    std::cout << "upper group       : "
              << std::bitset<32>(r.upper_group)
              << " count=" << r.upper_active << "\n";

    std::cout << "lower mask        : "
              << std::bitset<32>(0x0F0F0F0Fu) << "\n";

    std::cout << "lower group       : "
              << std::bitset<32>(r.lower_group)
              << " count=" << r.lower_active << "\n";

    std::cout << "total active      : "
              << r.total_active << " / 32\n";

    if (r.upper_high_activity) {
        std::cout << "Upper lane groups have high activity\n";
    }

    if (r.lower_low_activity) {
        std::cout << "Lower lane groups have low activity\n";
    }

    if (r.balanced_activity) {
        std::cout << "Upper and lower lane groups are balanced\n";
    }

    if (r.skewed_to_upper) {
        std::cout << "Activity is skewed toward upper lane groups\n";
    }

    if (r.skewed_to_lower) {
        std::cout << "Activity is skewed toward lower lane groups\n";
    }
}


// ============================================================================
// main() runs on CPU.
//
// CPU responsibilities:
//     1. Prepare test lane masks.
//     2. Allocate GPU memory.
//     3. Copy masks to GPU.
//     4. Launch CUDA kernels.
//     5. Copy results back.
//     6. Print verification output.
// ============================================================================
int main()
{
    // ------------------------------------------------------------------------
    // Test masks.
    //
    // First one is exactly from your attached C++ program:
    //
    //     uint32_t active_lanes = 0xFF00F00F;
    //
    // Additional masks help verify high, low, dense, empty, and mixed cases.
    // ------------------------------------------------------------------------
    std::vector<uint32_t> h_masks = {
        0xFF00F00Fu,   // Original example
        0xF0F0F0F0u,   // Upper groups only
        0x0F0F0F0Fu,   // Lower groups only
        0xFFFFFFFFu,   // All lanes active
        0x00000000u,   // No lanes active
        0x0000000Fu,   // Only lanes 0..3 active
        0xFFFF0000u    // Upper half of the 32-bit lane mask active
    };

    // Number of masks.
    int n = static_cast<int>(h_masks.size());

    // CPU result buffer for direct bitmap-analysis kernel.
    std::vector<LaneMaskResult> h_results(n);

    // CPU result for warp-ballot demo.
    LaneMaskResult h_ballot_result{};

    // GPU pointers.
    uint32_t* d_masks = nullptr;
    LaneMaskResult* d_results = nullptr;
    LaneMaskResult* d_ballot_result = nullptr;

    // Memory sizes.
    size_t input_bytes = n * sizeof(uint32_t);
    size_t output_bytes = n * sizeof(LaneMaskResult);

    // Allocate GPU memory for input masks.
    CUDA_CHECK(cudaMalloc(&d_masks, input_bytes));

    // Allocate GPU memory for direct analysis results.
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // Allocate GPU memory for one warp-ballot result.
    CUDA_CHECK(cudaMalloc(&d_ballot_result, sizeof(LaneMaskResult)));

    // Copy input masks from CPU to GPU.
    CUDA_CHECK(cudaMemcpy(
        d_masks,
        h_masks.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // ------------------------------------------------------------------------
    // Launch direct bitmap-analysis kernel.
    //
    // One CUDA thread analyzes one 32-bit lane mask.
    // ------------------------------------------------------------------------
    int threads_per_block = 256;
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    analyze_active_lane_masks_kernel<<<blocks, threads_per_block>>>(
        d_masks,
        d_results,
        n
    );

    // Check direct kernel launch.
    CUDA_CHECK(cudaGetLastError());

    // Wait for direct kernel to finish.
    CUDA_CHECK(cudaDeviceSynchronize());

    // ------------------------------------------------------------------------
    // Launch real warp-ballot demo.
    //
    // We launch exactly one block with 32 threads.
    // That gives one full CUDA warp.
    // ------------------------------------------------------------------------
    warp_ballot_demo_kernel<<<1, 32>>>(d_ballot_result);

    // Check ballot kernel launch.
    CUDA_CHECK(cudaGetLastError());

    // Wait for ballot kernel to finish.
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy direct results from GPU to CPU.
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // Copy ballot result from GPU to CPU.
    CUDA_CHECK(cudaMemcpy(
        &h_ballot_result,
        d_ballot_result,
        sizeof(LaneMaskResult),
        cudaMemcpyDeviceToHost
    ));

    // Print direct bitmap-analysis results.
    for (int i = 0; i < n; ++i) {
        std::string title = "DIRECT MASK " + std::to_string(i);
        print_result(h_results[i], title.c_str());
    }

    // Print warp-ballot result.
    print_result(h_ballot_result, "WARP BALLOT GENERATED MASK");

    // Free GPU memory.
    CUDA_CHECK(cudaFree(d_masks));
    CUDA_CHECK(cudaFree(d_results));
    CUDA_CHECK(cudaFree(d_ballot_result));

    return 0;
}
