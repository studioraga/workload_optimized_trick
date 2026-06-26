
#include <iostream>
#include <cstdint>
#include <bit> // popcount C++20
/*
 * Sometimes we do not only care about total occupancy. 
 * We care where the occupancy is.
 *
 * Example:
 * low region  = cheaper memory region
 * high region = expensive memory region
 *
 * low lanes  = first half of warp/group
 * high lanes = second half of warp/group
 *
 * g++ -std=c++20 -Wall -Wextra -O2 4.checking_high-half_and_low-half_occupancy_separately.cpp 
 * -o checking_high-half_and_low-half_occupancy_separatel
 */

void analyze_high_low(uint32_t mask) {
    uint32_t high = mask & 0xF0F0F0F0;
    uint32_t low  = mask & 0x0F0F0F0F;

    int high_count = std::popcount(high);
    int low_count  = std::popcount(low);

    std::cout << "high_count = " << high_count << "\n";
    std::cout << "low_count  = " << low_count << "\n";

    if (high_count >= 12) {
        std::cout << "High region has HIGH occupancy\n";
    }

    if (low_count <= 4) {
        std::cout << "Low region has LOW occupancy\n";
    }

    if (high_count > low_count * 2) {
        std::cout << "Occupancy is skewed toward high region\n";
    }
}

int main() {
    uint32_t mask = 0xF0F0F00F;
    //uint32_t mask = 0xABCD1234;

    analyze_high_low(mask);

    return 0;
}
