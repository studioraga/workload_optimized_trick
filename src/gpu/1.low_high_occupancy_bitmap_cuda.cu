#include <cuda_runtime.h>   // CUDA runtime APIs: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary view of 32-bit values
#include <vector>           // CPU-side input/output arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

/*
 source ~/.config/cuda-13.3.env
 nvcc -std=c++17 -O3 -arch=sm_120 1.low_high_occupancy_bitmap_cuda.cu -o low_high_occupancy_bitmap_cuda
 ./low_high_occupancy_bitmap_cuda
*/ 

// ------------------------------------------------------------
// CUDA error-checking helper.
// Every CUDA API call should be checked during learning/testing.
// ------------------------------------------------------------
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__   \
                      << " : " << cudaGetErrorString(err) << std::endl;    \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// ------------------------------------------------------------
// Result structure.
// One CUDA thread fills one Result for one 32-bit lane.
// ------------------------------------------------------------
struct NibbleResult {
    uint32_t lane;          // Original 32-bit input value
    uint32_t high_nibbles;  // lane & 0xF0F0F0F0
    uint32_t low_nibbles;   // lane & 0x0F0F0F0F

    int high_bit_count;     // Number of set bits in high_nibbles
    int low_bit_count;      // Number of set bits in low_nibbles
    int total_bit_count;    // Number of set bits in full lane
};

// ------------------------------------------------------------
// CUDA kernel.
// Each GPU thread processes one uint32_t lane.
// ------------------------------------------------------------
__global__ void split_low_high_nibbles_kernel(
    const uint32_t* lanes,      // Device input array
    NibbleResult* results,      // Device output array
    int n                       // Number of lanes
) {
    // Global thread index:
    // blockIdx.x tells which block we are in.
    // blockDim.x tells how many threads per block.
    // threadIdx.x tells which thread inside the block.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check.
    // The last block may have extra threads, so they must not read past n.
    if (idx >= n) {
        return;
    }

    // Same input concept as your CPU code:
    // one 32-bit word represents packed occupancy/state bits.
    uint32_t lane = lanes[idx];

    // Same masks as your C++ program.
    // HIGH_MASK keeps bits 7..4 of every byte and clears bits 3..0.
    const uint32_t HIGH_MASK = 0xF0F0F0F0u;

    // LOW_MASK keeps bits 3..0 of every byte and clears bits 7..4.
    const uint32_t LOW_MASK = 0x0F0F0F0Fu;

    // Same operation as:
    // uint32_t high_nibbles = lane & 0xF0F0F0F0;
    uint32_t high = lane & HIGH_MASK;

    // Same operation as:
    // uint32_t low_nibbles = lane & 0x0F0F0F0F;
    uint32_t low = lane & LOW_MASK;

    // Store original lane.
    results[idx].lane = lane;

    // Store separated high-nibble result.
    results[idx].high_nibbles = high;

    // Store separated low-nibble result.
    results[idx].low_nibbles = low;

    // __popc is CUDA's fast 32-bit population count instruction.
    // It counts how many bits are set to 1.
    results[idx].high_bit_count = __popc(high);
    results[idx].low_bit_count = __popc(low);
    results[idx].total_bit_count = __popc(lane);
}

// ------------------------------------------------------------
// Host-side helper to print one result in binary.
// std::bitset is CPU-side only here.
// Do not use std::bitset inside CUDA device code.
// ------------------------------------------------------------
void print_result(const NibbleResult& r, int index)
{
    std::cout << "============================================================\n";
    std::cout << "case index    = " << index << "\n";

    std::cout << "lane hex      = 0x"
              << std::hex << std::uppercase << r.lane
              << std::dec << "\n";

    std::cout << "lane bits     = "
              << std::bitset<32>(r.lane) << "\n";

    std::cout << "high mask     = "
              << std::bitset<32>(0xF0F0F0F0u) << "\n";

    std::cout << "high result   = "
              << std::bitset<32>(r.high_nibbles)
              << "   hex=0x" << std::hex << std::uppercase << r.high_nibbles
              << std::dec << "\n";

    std::cout << "low mask      = "
              << std::bitset<32>(0x0F0F0F0Fu) << "\n";

    std::cout << "low result    = "
              << std::bitset<32>(r.low_nibbles)
              << "   hex=0x" << std::hex << std::uppercase << r.low_nibbles
              << std::dec << "\n";

    std::cout << "high bit cnt  = " << r.high_bit_count << "\n";
    std::cout << "low bit cnt   = " << r.low_bit_count << "\n";
    std::cout << "total bit cnt = " << r.total_bit_count << "\n";
}

// ------------------------------------------------------------
// CPU main function.
// This allocates input, copies it to GPU, launches kernel,
// copies result back, and prints it.
// ------------------------------------------------------------
int main()
{
    // Multiple test cases.
    // First one is the same as your attached C++ code.
    std::vector<uint32_t> h_lanes = {
        0xABCD1234u,  // Same as your CPU example: AB CD 12 34
        0xF0F0F0F0u,  // Only high nibbles occupied
        0x0F0F0F0Fu,  // Only low nibbles occupied
        0xFFFFFFFFu,  // All bits occupied
        0x00000000u,  // No bits occupied
        0x12345678u,  // Mixed pattern
        0xAAAAAAAAu,  // Alternating 1010 pattern
        0x55555555u   // Alternating 0101 pattern
    };

    // Number of 32-bit words to process.
    int n = static_cast<int>(h_lanes.size());

    // Host output vector.
    std::vector<NibbleResult> h_results(n);

    // Device pointers.
    uint32_t* d_lanes = nullptr;
    NibbleResult* d_results = nullptr;

    // Calculate memory sizes.
    size_t input_bytes = n * sizeof(uint32_t);
    size_t output_bytes = n * sizeof(NibbleResult);

    // Allocate GPU memory for input lanes.
    CUDA_CHECK(cudaMalloc(&d_lanes, input_bytes));

    // Allocate GPU memory for output results.
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // Copy input from CPU memory to GPU memory.
    CUDA_CHECK(cudaMemcpy(
        d_lanes,
        h_lanes.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // CUDA execution configuration.
    // 256 threads per block is a common starting point.
    int threads_per_block = 256;

    // Number of blocks needed to cover n elements.
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    // Launch CUDA kernel.
    split_low_high_nibbles_kernel<<<blocks, threads_per_block>>>(
        d_lanes,
        d_results,
        n
    );

    // Check kernel launch error.
    CUDA_CHECK(cudaGetLastError());

    // Wait until kernel finishes.
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy output from GPU memory back to CPU memory.
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // Print all results on CPU side.
    for (int i = 0; i < n; ++i) {
        print_result(h_results[i], i);
    }

    // Free GPU memory.
    CUDA_CHECK(cudaFree(d_lanes));
    CUDA_CHECK(cudaFree(d_results));

    return 0;
}
