
#include <iostream>
#include <bitset>
#include <cstdint>
#include <bit> // popcount

/*
 *
 */

void analyze_occupancy(uint32_t lane)
{
	uint32_t high_mask = 0xF0F0F0F0; // 
	uint32_t low_mask  = 0x0F0F0F0F; // 
	
	uint32_t high_occupied = lane & high_mask; 
	uint32_t low_occupied  = lane & low_mask;

	int high_count = std::popcount(high_occupied);		
	int low_count  = std::popcount(low_occupied);		
	int total      = std::popcount(lane);		
	
	std::cout << "lane bits         = " << std::bitset<32>(lane) << "\n";
	std::cout << "high occupied     = " << std::bitset<32>(high_occupied)  
		  << "\n count =" << high_count << "\n";
	std::cout << "low occupied      = " << std::bitset<32>(low_occupied)  
		  << "\n count =" << low_count << "\n";
	std::cout << "total occupied =" << total << " / 32\n";

	if (total <= 8) {
	       std::cout << "Occupancy level: LOW\n";
	} else if (total >= 24) {
	       std::cout << "Occupancy level: HIGH\n";
	} else {
	       std::cout << "Occupancy level: MIXED\n";
	}

	if (high_count > low_count) {
	       std::cout << "More occupancy in HIGH nibbles\n";
	} else if (low_count > high_count) {
	       std::cout << "More occupancy in LOW nibbles\n";
	} else {
	       std::cout << "HIGH and LOW occupancy are balanced\n";
	}       

}

int main()
{
	uint32_t lane1 = 0xF0F00000; // high side bits are mostly occupied
	uint32_t lane2=  0x00000F0F; // low side bits are mostlt occupied
	uint32_t lane3 = 0xFFFFFFFF; // full occupied
	uint32_t lane4 = 0x00000003; // very low occupied

	std::cout << "\n------ LANE1 ------\n";
    	analyze_occupancy(lane1);

	std::cout << "\n------ LANE2 ------\n";
    	analyze_occupancy(lane2);

	std::cout << "\n------ LANE3 ------\n";
    	analyze_occupancy(lane3);

	std::cout << "\n------ LANE4 ------\n";
    	analyze_occupancy(lane4);

	return 0;
}	

