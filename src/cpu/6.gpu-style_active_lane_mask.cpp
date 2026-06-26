/*
 * In GPU thinking, a “lane” often means a thread lane inside a warp/wavefront.
 * A 32-bit mask can represent 32 lanes:
 * 
 * bit 0  = lane 0 active
 * bit 1  = lane 1 active
 * ...
 * bit 31 = lane 31 active
 * 
 *
 * This is useful when designing GPU kernels where you want to know whether 
 * work is distributed evenly or skewed across lanes.
 *
 * Important clarification:
 *
 * In CUDA, “occupancy” often means active warps per SM.
 * But at the bit-mask level, we often talk about lane activity or slot occupancy.
 * So lane & 0xF0F0F0F0 expression is closer to lane-mask / bitmap occupancy analysis.
 *
 */

#include <iostream>
#include <bit>
#include <bitset>
#include <cstdint>

int main() {
    uint32_t active_lanes = 0xFF00F00F;

    uint32_t upper_group = active_lanes & 0xF0F0F0F0;
    uint32_t lower_group = active_lanes & 0x0F0F0F0F;

    int upper_active = std::popcount(upper_group);
    int lower_active = std::popcount(lower_group);

    std::cout << "active lanes : " << std::bitset<32>(active_lanes) << "\n";
    std::cout << "upper group  : " << std::bitset<32>(upper_group)
              << " count=" << upper_active << "\n";
    std::cout << "lower group  : " << std::bitset<32>(lower_group)
              << " count=" << lower_active << "\n";

    if (upper_active >= 12) {
        std::cout << "Upper lane groups have high activity\n";
    }

    if (lower_active <= 4) {
        std::cout << "Lower lane groups have low activity\n";
    }

    return 0;
}
