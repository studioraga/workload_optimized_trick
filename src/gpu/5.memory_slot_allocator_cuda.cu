#include <cuda_runtime.h>   // CUDA runtime APIs: cudaMalloc, cudaMemcpy, cudaFree
#include <iostream>         // CPU-side printing
#include <bitset>           // CPU-side binary display
#include <vector>           // CPU-side test arrays
#include <cstdint>          // uint32_t
#include <cstdlib>          // std::exit

// ============================================================================
// CUDA error-checking macro.
//
// CUDA API calls can fail. This macro prints the source file, line number,
// and CUDA error string so you can debug quickly on Node1.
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
// One CUDA thread analyzes one 32-bit memory-slot bitmap and writes one result.
// ============================================================================
struct AllocatorResult {
    uint32_t occupied;            // Original bitmap: 1 = occupied, 0 = free

    uint32_t free_all;            // ~occupied
    uint32_t free_low;            // (~occupied) & 0x0F0F0F0F
    uint32_t free_high;           // (~occupied) & 0xF0F0F0F0

    int free_low_count;           // Number of free bits in low-nibble regions
    int free_high_count;          // Number of free bits in high-nibble regions
    int total_free_count;         // Number of free bits in entire 32-bit word

    int has_free_low;             // 1 if free_low has at least one free slot
    int has_free_high;            // 1 if free_high has at least one free slot
    int high_slots_fully_used;    // 1 if free_high_count == 0

    int first_free_low_slot;      // First free low slot index, or -1
    int first_free_high_slot;     // First free high slot index, or -1
};


// ============================================================================
// CUDA kernel.
//
// This is the GPU equivalent of your CPU memory-slot allocator logic.
//
// CPU version:
//     uint32_t free_low  = (~occupied) & 0x0F0F0F0F;
//     uint32_t free_high = (~occupied) & 0xF0F0F0F0;
//
// CUDA version:
//     each GPU thread does the same work for one occupied bitmap.
// ============================================================================
__global__ void analyze_memory_slots_kernel(
    const uint32_t* occupied_masks,    // GPU input array
    AllocatorResult* results,          // GPU output array
    int n                              // Number of bitmaps
) {
    // ------------------------------------------------------------------------
    // Compute global thread index.
    //
    // blockIdx.x  = current CUDA block ID
    // blockDim.x  = number of threads per block
    // threadIdx.x = thread ID inside the current block
    //
    // Example:
    // thread 0 analyzes occupied_masks[0]
    // thread 1 analyzes occupied_masks[1]
    // thread 2 analyzes occupied_masks[2]
    // ------------------------------------------------------------------------
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ------------------------------------------------------------------------
    // Boundary check.
    //
    // The CUDA launch may create more threads than input elements.
    // Extra threads must return without reading/writing invalid memory.
    // ------------------------------------------------------------------------
    if (idx >= n) {
        return;
    }

    // ------------------------------------------------------------------------
    // Load one occupied bitmap from GPU global memory.
    //
    // In this bitmap:
    //     bit = 1 means memory slot is occupied
    //     bit = 0 means memory slot is free
    // ------------------------------------------------------------------------
    uint32_t occupied = occupied_masks[idx];

    // ------------------------------------------------------------------------
    // Same idea as your C++ code:
    //
    //     uint32_t free_slots = ~occupied;
    //
    // Inverting the bits changes:
    //     occupied 1 -> free 0
    //     occupied 0 -> free 1
    // ------------------------------------------------------------------------
    uint32_t free_all = ~occupied;

    // ------------------------------------------------------------------------
    // Low-nibble mask.
    //
    // 0x0F0F0F0F =
    // 00001111 00001111 00001111 00001111
    //
    // This keeps only the low 4 bits of every byte.
    // ------------------------------------------------------------------------
    const uint32_t LOW_NIBBLE_MASK = 0x0F0F0F0Fu;

    // ------------------------------------------------------------------------
    // High-nibble mask.
    //
    // 0xF0F0F0F0 =
    // 11110000 11110000 11110000 11110000
    //
    // This keeps only the high 4 bits of every byte.
    // ------------------------------------------------------------------------
    const uint32_t HIGH_NIBBLE_MASK = 0xF0F0F0F0u;

    // ------------------------------------------------------------------------
    // Same as your CPU code:
    //
    //     uint32_t free_low = (~occupied) & 0x0F0F0F0F;
    //
    // This finds free slots only in low-nibble regions.
    // ------------------------------------------------------------------------
    uint32_t free_low = free_all & LOW_NIBBLE_MASK;

    // ------------------------------------------------------------------------
    // Same as your CPU code:
    //
    //     uint32_t free_high = (~occupied) & 0xF0F0F0F0;
    //
    // This finds free slots only in high-nibble regions.
    // ------------------------------------------------------------------------
    uint32_t free_high = free_all & HIGH_NIBBLE_MASK;

    // ------------------------------------------------------------------------
    // CUDA equivalent of std::popcount().
    //
    // CPU C++20:
    //     std::popcount(value)
    //
    // CUDA device code:
    //     __popc(value)
    //
    // __popc counts the number of 1 bits in a 32-bit integer.
    // ------------------------------------------------------------------------
    int free_low_count  = __popc(free_low);
    int free_high_count = __popc(free_high);
    int total_free      = __popc(free_all);

    // ------------------------------------------------------------------------
    // Same decision as your CPU code:
    //
    //     if (std::popcount(free_low) > 0)
    //         There is free capacity in low slots
    //
    // GPU stores the condition as 1 or 0.
    // ------------------------------------------------------------------------
    int has_free_low = 0;

    if (free_low_count > 0) {
        has_free_low = 1;
    }

    // ------------------------------------------------------------------------
    // Similar check for high slots.
    //
    // This is useful for allocator policy:
    //     prefer low slots first
    //     use high slots only if low slots are full
    // ------------------------------------------------------------------------
    int has_free_high = 0;

    if (free_high_count > 0) {
        has_free_high = 1;
    }

    // ------------------------------------------------------------------------
    // Same decision as your CPU code:
    //
    //     if (std::popcount(free_high) == 0)
    //         High slots are fully occupied
    // ------------------------------------------------------------------------
    int high_slots_fully_used = 0;

    if (free_high_count == 0) {
        high_slots_fully_used = 1;
    }

    // ------------------------------------------------------------------------
    // Find first free slot in low region.
    //
    // __ffs(x) returns the 1-based position of the least-significant set bit.
    //
    // Example:
    //     x = 00001000
    //     __ffs(x) returns 4
    //
    // We subtract 1 to convert it to a 0-based slot index.
    // If no bit is set, store -1.
    // ------------------------------------------------------------------------
    int first_free_low_slot = -1;

    if (free_low != 0) {
        first_free_low_slot = __ffs(static_cast<int>(free_low)) - 1;
    }

    // ------------------------------------------------------------------------
    // Find first free slot in high region.
    //
    // Same method as low region, but using free_high.
    // ------------------------------------------------------------------------
    int first_free_high_slot = -1;

    if (free_high != 0) {
        first_free_high_slot = __ffs(static_cast<int>(free_high)) - 1;
    }

    // ------------------------------------------------------------------------
    // Store all results into GPU output memory.
    //
    // CPU will copy this structure back and print it.
    // ------------------------------------------------------------------------
    results[idx].occupied = occupied;
    results[idx].free_all = free_all;
    results[idx].free_low = free_low;
    results[idx].free_high = free_high;

    results[idx].free_low_count = free_low_count;
    results[idx].free_high_count = free_high_count;
    results[idx].total_free_count = total_free;

    results[idx].has_free_low = has_free_low;
    results[idx].has_free_high = has_free_high;
    results[idx].high_slots_fully_used = high_slots_fully_used;

    results[idx].first_free_low_slot = first_free_low_slot;
    results[idx].first_free_high_slot = first_free_high_slot;
}


// ============================================================================
// CPU-side result printer.
//
// CUDA kernels should not print in normal benchmark-style programs.
// The GPU computes compact results, then CPU prints them clearly.
// ============================================================================
void print_result(const AllocatorResult& r, int index)
{
    std::cout << "\n================ MEMORY BITMAP " << index << " ================\n";

    std::cout << "occupied                         : "
              << std::bitset<32>(r.occupied) << "\n";

    std::cout << "free all                         : "
              << std::bitset<32>(r.free_all) << "\n";

    std::cout << "lower nibbles mask               : "
              << std::bitset<32>(0x0F0F0F0Fu) << "\n";

    std::cout << "free low                         : "
              << std::bitset<32>(r.free_low) << "\n";

    std::cout << "higher nibbles mask              : "
              << std::bitset<32>(0xF0F0F0F0u) << "\n";

    std::cout << "free high                        : "
              << std::bitset<32>(r.free_high) << "\n";

    std::cout << "free low count                   : "
              << r.free_low_count << "\n";

    std::cout << "free high count                  : "
              << r.free_high_count << "\n";

    std::cout << "total free count                 : "
              << r.total_free_count << " / 32\n";

    std::cout << "first free low slot              : "
              << r.first_free_low_slot << "\n";

    std::cout << "first free high slot             : "
              << r.first_free_high_slot << "\n";

    if (r.has_free_low) {
        std::cout << "There is free capacity in low slots\n";
    } else {
        std::cout << "Low slots are fully occupied\n";
    }

    if (r.high_slots_fully_used) {
        std::cout << "High slots are fully occupied\n";
    } else {
        std::cout << "There is free capacity in high slots\n";
    }
}


// ============================================================================
// main() runs on CPU.
//
// CPU responsibilities:
//     1. Prepare occupied-slot bitmaps.
//     2. Allocate GPU memory.
//     3. Copy input bitmaps to GPU.
//     4. Launch CUDA kernel.
//     5. Copy results back.
//     6. Print verification output.
// ============================================================================
int main()
{
    // ------------------------------------------------------------------------
    // First value is the same as your attached C++ program:
    //
    //     occupied = 0xF0F0000F
    //
    // Meaning:
    //     1 bits are occupied slots
    //     0 bits are free slots
    // ------------------------------------------------------------------------
    std::vector<uint32_t> h_occupied_masks = {
        0xF0F0000Fu,   // Same as original program
        0xFFFFFFFFu,   // All 32 slots occupied
        0x00000000u,   // All 32 slots free
        0x0F0F0F0Fu,   // Low nibbles occupied, high nibbles free
        0xF0F0F0F0u,   // High nibbles occupied, low nibbles free
        0xAAAA5555u    // Mixed allocator pattern
    };

    // Number of bitmaps to process.
    int n = static_cast<int>(h_occupied_masks.size());

    // CPU-side output buffer.
    std::vector<AllocatorResult> h_results(n);

    // GPU-side input and output pointers.
    uint32_t* d_occupied_masks = nullptr;
    AllocatorResult* d_results = nullptr;

    // Calculate memory sizes.
    size_t input_bytes = n * sizeof(uint32_t);
    size_t output_bytes = n * sizeof(AllocatorResult);

    // Allocate GPU memory for input occupied bitmaps.
    CUDA_CHECK(cudaMalloc(&d_occupied_masks, input_bytes));

    // Allocate GPU memory for output result structures.
    CUDA_CHECK(cudaMalloc(&d_results, output_bytes));

    // Copy input bitmaps from CPU memory to GPU memory.
    CUDA_CHECK(cudaMemcpy(
        d_occupied_masks,
        h_occupied_masks.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // Use 256 threads per block as a normal starting point.
    int threads_per_block = 256;

    // Compute number of blocks using ceiling division.
    int blocks = (n + threads_per_block - 1) / threads_per_block;

    // Launch CUDA kernel.
    //
    // One CUDA thread analyzes one 32-slot allocator bitmap.
    analyze_memory_slots_kernel<<<blocks, threads_per_block>>>(
        d_occupied_masks,
        d_results,
        n
    );

    // Check kernel launch error.
    CUDA_CHECK(cudaGetLastError());

    // Wait until GPU completes.
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy GPU results back to CPU.
    CUDA_CHECK(cudaMemcpy(
        h_results.data(),
        d_results,
        output_bytes,
        cudaMemcpyDeviceToHost
    ));

    // Print verification results.
    for (int i = 0; i < n; ++i) {
        print_result(h_results[i], i);
    }

    // Free GPU memory.
    CUDA_CHECK(cudaFree(d_occupied_masks));
    CUDA_CHECK(cudaFree(d_results));

    return 0;
}
