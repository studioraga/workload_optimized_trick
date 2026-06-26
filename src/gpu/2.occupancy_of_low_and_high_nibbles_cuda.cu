#include <cuda_runtime.h>   // CUDA runtime APIs: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary printing
#include <vector>           // CPU-side arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

// ============================================================================
// CUDA error checking macro.
// Any CUDA API call can fail, so during learning/testing we always check errors.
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
// OccupancyClass gives a numeric label for the occupancy level.
// CUDA kernels should avoid printing strings directly for this type of demo.
// Instead, GPU writes an enum/int result and CPU converts it to readable text.
// ============================================================================
enum OccupancyClass {
    OCC_LOW   = 0,
    OCC_MIXED = 1,
    OCC_HIGH  = 2
};


// ============================================================================
// NibbleBalance tells whether high nibbles or low nibbles contain more set bits.
// ============================================================================
enum NibbleBalance {
    HIGH_MORE = 0,
    LOW_MORE  = 1,
    BALANCED  = 2
};


// ============================================================================
// Result structure.
// One GPU thread writes one result structure for one 32-bit lane.
// ============================================================================
struct OccupancyResult {
    uint32_t lane;              // Original input lane

    uint32_t high_occupied;     // lane & 0xF0F0F0F0
    uint32_t low_occupied;      // lane & 0x0F0F0F0F

    int high_count;             // Number of set bits in high_occupied
    int low_count;              // Number of set bits in low_occupied
    int total_count;            // Number of set bits in full lane

    int occupancy_class;        // LOW / MIXED / HIGH
    int nibble_balance;         // HIGH_MORE / LOW_MORE / BALANCED
};


// ============================================================================
// CUDA kernel.
// This is the GPU equivalent of your CPU analyze_occupancy(uint32_t lane).
//
// CPU version:
//     analyze_occupancy(lane1);
//     analyze_occupancy(lane2);
//     analyze_occupancy(lane3);
//     analyze_occupancy(lane4);
//
// CUDA version:
//     thread 0 analyzes lane[0]
//     thread 1 analyzes lane[1]
//     thread 2 analyzes lane[2]
//     thread 3 analyzes lane[3]
// ============================================================================
__global__ void analyze_occupancy_kernel(
    const uint32_t* lanes,        // GPU input array
    OccupancyResult* results,     // GPU output array
    int n                         // Number of lanes
) {
    // ------------------------------------------------------------------------
    // Calculate the unique global thread index.
    //
    // blockIdx.x  = which block this thread belongs to
    // blockDim.x  = number of threads per block
    // threadIdx.x = local thread index inside the block
    //
    // Example with 256 threads per block:
    // block 0, thread 0 -> idx 0
    // block 0, thread 1 -> idx 1
    // block 1, thread 0 -> idx 256
    // ------------------------------------------------------------------------
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ------------------------------------------------------------------------
    // Boundary guard.
    // CUDA may launch more threads than exact data count.
    // Extra threads must return without touching memory.
    // ------------------------------------------------------------------------
    if (idx >= n) {
        return;
    }

    // ------------------------------------------------------------------------
    // Load one 32-bit lane from GPU global memory.
    // This corresponds to the uint32_t lane argument in your CPU function.
    // ------------------------------------------------------------------------
    uint32_t lane = lanes[idx];

    // ------------------------------------------------------------------------
    // Same high-mask used in your C++ code.
    //
    // 0xF0F0F0F0 in binary:
    // 11110000 11110000 11110000 11110000
    //
    // It keeps the high nibble of every byte and clears the low nibble.
    // ------------------------------------------------------------------------
    const uint32_t high_mask = 0xF0F0F0F0u;

    // ------------------------------------------------------------------------
    // Same low-mask used in your C++ code.
    //
    // 0x0F0F0F0F in binary:
    // 00001111 00001111 00001111 00001111
    //
    // It keeps the low nibble of every byte and clears the high nibble.
    // ------------------------------------------------------------------------
    const uint32_t low_mask = 0x0F0F0F0Fu;

    // ------------------------------------------------------------------------
    // Same logic as:
    //
    // uint32_t high_occupied = lane & high_mask;
    // ------------------------------------------------------------------------
    uint32_t high_occupied = lane & high_mask;

    // ------------------------------------------------------------------------
    // Same logic as:
    //
    // uint32_t low_occupied = lane & low_mask;
    // ------------------------------------------------------------------------
    uint32_t low_occupied = lane & low_mask;

    // ------------------------------------------------------------------------
    // CUDA equivalent of std::popcount for 32-bit integers.
    //
    // CPU C++20:
    //     std::popcount(value)
    //
    // CUDA device code:
    //     __popc(value)
    //
    // __popc returns number of 1-bits in a 32-bit integer.
    // ------------------------------------------------------------------------
    int high_count = __popc(high_occupied);
    int low_count  = __popc(low_occupied);
    int total      = __popc(lane);

    // ------------------------------------------------------------------------
    // Same occupancy classification as your CPU code:
    //
    // if total <= 8      -> LOW
    // else if total >=24 -> HIGH
    // else               -> MIXED
    // ------------------------------------------------------------------------
    int occ_class;

    if (total <= 8) {
        occ_class = OCC_LOW;
    } else if (total >= 24) {
        occ_class = OCC_HIGH;
    } else {
        occ_class = OCC_MIXED;
    }

    // ------------------------------------------------------------------------
    // Same high-vs-low comparison as your CPU code:
    //
    // if high_count > low_count      -> more occupancy in high nibbles
    // else if low_count > high_count -> more occupancy in low nibbles
    // else                           -> balanced
    // ------------------------------------------------------------------------
    int balance;

    if (high_count > low_count) {
        balance = HIGH_MORE;
    } else if (low_count > high_count) {
        balance = LOW_MORE;
    } else {
        balance = BALANCED;
    }

    // ------------------------------------------------------------------------
    // Store all results into output array.
    // CPU will copy this result back and print it.
    // ------------------------------------------------------------------------
    results[idx].lane = lane;
    results[idx].high_occupied = high_occupied;
    results[idx].low_occupied = low_occupied;
    results[idx].high_count = high_count;
    results[idx].low_count = low_count;
    results[idx].total_count = total;
    results[idx].occupancy_class = occ_class;
    results[idx].nibble_balance = balance;
}


// ============================================================================
// CPU helper: convert occupancy class integer to readable string.
// This is CPU-side only.
// ============================================================================
const char* occupancy_class_to_string(int value)
{
    if (value == OCC_LOW) {
        return "LOW";
    }

    if (value == OCC_HIGH) {
        return "HIGH";
    }

    return "MIXED";
}


// ============================================================================
// CPU helper: convert high/low balance integer to readable string.
// This is CPU-side only.
// ============================================================================
const char* nibble_balance_to_string(int value)
{
    if (value == HIGH_MORE) {
        return "More occupancy in HIGH nibbles";
    }

    if (value == LOW_MORE) {
        return "More occupancy in LOW nibbles";
    }

    return "HIGH and LOW occupancy are balanced";
}


// ============================================================================
// CPU helper: print result in the same style as your original C++ code.
// std::bitset is used only on CPU side.
// ============================================================================
void print_result(const OccupancyResult& r, int index)
{
    std::cout << "\n------ LANE " << index << " ------\n";

    std::cout << "lane hex          = 0x"
              << std::hex << std::uppercase << r.lane
              << std::dec << "\n";

    std::cout << "lane bits         = "
              << std::bitset<32>(r.lane) << "\n";

    std::cout << "high mask         = "
              << std::bitset<32>(0xF0F0F0F0u) << "\n";

    std::cout << "high occupied     = "
              << std::bitset<32>(r.high_occupied)
              << "\ncount             = "
              << r.high_count << "\n";

    std::cout << "low mask          = "
              << std::bitset<32>(0x0F0F0F0Fu) << "\n";

    std::cout << "low occupied      = "
              << std::bitset<32>(r.low_occupied)
              << "\ncount             = "
              << r.low_count << "\n";

    std::cout << "total occupied    = "
              << r.total_count << " / 32\n";

    std::cout << "Occupancy level   = "
              << occupancy_class_to_string(r.occupancy_class) << "\n";

    std::cout << nibble_balance_to_string(r.nibble_balance) << "\n";
}


// ============================================================================
// main() runs on CPU.
// It prepares data, copies data to GPU, launches kernel,
// copies results back, and prints verification output.
// ============================================================================
int main()
{
    // ------------------------------------------------------------------------
    // Same test lanes as your attached C++ program.
    // ------------------------------------------------------------------------
    std::vector<uint32_t> h_lanes = {
        0xF0F00000u,  // lane1: high side bits are mostly occupied
        0x00000F0Fu,  // lane2: low side bits are mostly occupied
        0xFFFFFFFFu,  // lane3: fully occupied
        0x00000003u   // lane4: very low occupied
    };

    // ------------------------------------------------------------------------
    // Number of lanes.
    // ------------------------------------------------------------------------
    int n = static_cast<int>(h_lanes.size());

    // ------------------------------------------------------------------------
    // CPU output buffer.
    // After GPU finishes, results come back here.
    // ------------------------------------------------------------------------
    std::vector<OccupancyResult> h_results(n);

    // ------------------------------------------------------------------------
    // GPU input and output pointers.
    // ------------------------------------------------------------------------
    uint32_t* d_lanes = nullptr;
    OccupancyResult* d_results = nullptr;

    // ------------------------------------------------------------------------
    // Size of input and output buffers in bytes.
    // ------------------------------------------------------------------------
    size_t input_bytes = n * sizeof(uint32_t);
    size_t output_bytes = n * sizeof(OccupancyResult);

    // ------------------------------------------------------------------------
    // Allocate GPU memory for input lanes.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMalloc(&d_lanes, input_bytes));

    // ------------------------------------------------------------------------
    // Allocate GPU memory for output results.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // ------------------------------------------------------------------------
    // Copy input lanes from CPU memory to GPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(
        d_lanes,
        h_lanes.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // ------------------------------------------------------------------------
    // Choose CUDA launch configuration.
    //
    // 256 threads per block is a common starting value.
    // For only 4 lanes, this is overkill, but it keeps the pattern scalable.
    // ------------------------------------------------------------------------
    int threads_per_block = 256;

    // ------------------------------------------------------------------------
    // Compute number of blocks needed.
    //
    // Formula:
    // blocks = ceil(n / threads_per_block)
    // ------------------------------------------------------------------------
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    // ------------------------------------------------------------------------
    // Launch CUDA kernel.
    //
    // Each CUDA thread analyzes one 32-bit lane.
    // ------------------------------------------------------------------------
    analyze_occupancy_kernel<<<blocks, threads_per_block>>>(
        d_lanes,
        d_results,
        n
    );

    // ------------------------------------------------------------------------
    // Check whether kernel launch itself failed.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaGetLastError());

    // ------------------------------------------------------------------------
    // Wait for GPU to finish.
    // Without this, CPU may continue before kernel completes.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaDeviceSynchronize());

    // ------------------------------------------------------------------------
    // Copy result array from GPU memory back to CPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // ------------------------------------------------------------------------
    // Print results on CPU side.
    // ------------------------------------------------------------------------
    for (int i = 0; i < n; ++i) {
        print_result(h_results[i], i + 1);
    }

    // ------------------------------------------------------------------------
    // Free GPU memory.
    // ------------------------------------------------------------------------
    CUDA_CHECK(cudaFree(d_lanes));
    CUDA_CHECK(cudaFree(d_results));

    return 0;
}
