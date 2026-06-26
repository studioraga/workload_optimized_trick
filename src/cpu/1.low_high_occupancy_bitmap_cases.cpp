#include <iostream>
#include <bitset>
#include <cstdint>

/*
 * lane         = 10101011110011010001001000110100
 * high mask    = 11110000111100001111000011110000
 * high results = 10100000110000000001000000110000
 * low mask     = 00001111000011110000111100001111
 * low results  = 00001011000011010000001000000100
 */

int main()
{
	//uint32_t lane = 0xF0F0F0F0;
	uint32_t lane = 0xABCD1234; // hex bytes are: AB CD 12 34

	// So the mask lets you split a word into “high-half” and “low-half” information.
	// used where: 
	// systems programming, GPU programming, networking, memory allocators, 
	// image processing, and schedulers, we often represent occupancy using bits.
	uint32_t high_nibbles = lane & 0xF0F0F0F0; // hex bytes are: A0 C0 10 30
	uint32_t low_nibbles  = lane & 0x0F0F0F0F; // hex bytes are: 0B 0D 02 04

	std::cout << "lane         = " << std::bitset<32>(lane) << "\n";
	
	std::cout << "high mask    = " << std::bitset<32>(0xF0F0F0F0) << "\n";
	std::cout << "high results = " << std::bitset<32>(high_nibbles) << "\n";
	
	std::cout << "low mask    = " << std::bitset<32>(0x0F0F0F0F) << "\n";
	std::cout << "low results = " << std::bitset<32>(low_nibbles) << "\n";

}	
