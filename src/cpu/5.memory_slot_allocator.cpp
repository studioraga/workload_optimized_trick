/*
 *
 * Imagine you have 32 memory slots.
 *
 * 1 = occupied
 * 0 = free
 *
 * we can find free slots like this:
 *
 * uint32_t free_slots = ~occupied;
 *
 * Suppose we only want free slots in the low nibbles:
 *
 * uint32_t free_low_slots = (~occupied) & 0x0F0F0F0F;
 *
 * Or only free slots in the high nibbles:
 *
 * uint32_t free_high_slots = (~occupied) & 0xF0F0F0F0;
 *
 * This kind of design is used in:
 *
 * memory pools
 * ring buffers
 * descriptor tables
 * DMA buffer management
 * GPU work queues
 * thread work stealing
 */

#include <iostream>
#include <bitset>
#include <bit>
#include <cstdint>

int main() {
    uint32_t occupied = 0xF0F0000F;

    uint32_t free_low  = (~occupied) & 0x0F0F0F0F;
    uint32_t free_high = (~occupied) & 0xF0F0F0F0;

    std::cout << "occupied                         : " << std::bitset<32>(occupied) << "\n";
    std::cout << "Free                             : " << std::bitset<32>(~occupied) << "\n";
    std::cout << "lower nibbles                    : " << std::bitset<32>(0x0F0F0F0F) << "\n";
    std::cout << "free low                         : " << std::bitset<32>(free_low) << "\n";
    std::cout << "\n";
    std::cout << "Free                             : " << std::bitset<32>(~occupied) << "\n";
    std::cout << "higher nibbles                   : " << std::bitset<32>(0xF0F0F0F0) << "\n";
    std::cout << "free high                        : " << std::bitset<32>(free_high) << "\n";

    std::cout << "free low count  = " << std::popcount(free_low) << "\n";
    std::cout << "free high count = " << std::popcount(free_high) << "\n";

    if (std::popcount(free_low) > 0) {
        std::cout << "There is free capacity in low slots\n";
    }

    if (std::popcount(free_high) == 0) {
        std::cout << "High slots are fully occupied\n";
    }

    return 0;
}
