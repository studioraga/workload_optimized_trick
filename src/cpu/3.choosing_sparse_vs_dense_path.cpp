
#include <iostream>
#include <bitset>
#include <cstdint>
#include <bit> // popcount

/* This kind of logic is used in:
 *
 * GPU active lane masks
 * image tile occupancy
 * object detection grid occupancy
 * memory allocator slot maps
 * packet descriptor rings
 * thread/task schedulers
 * sparse matrix kernels
 *
 */

enum class Path {
	Sparse,
	Dense,
	Mixed
};

Path choose_path(uint32_t occupancy_mask)
{
	int active = std::popcount(occupancy_mask);

	if (active <= 8) {
		return Path::Sparse;
	}	
	if (active >= 24) {
		return Path::Dense;
	}

	return Path::Mixed;

}

void process_sparse(uint32_t mask)
{
	std::cout << "Process sparse path\n";

	for (int i = 0; i < 32; ++i) {
		if ( mask & (1U << i)) {
			std::cout << " process active slot " << i << "\n";
		}
    	}		

}


void process_dense(uint32_t mask)
{
	std::cout << "Process dense path\n";
	//Dense path may process all lanes and cheaply skip inactive ones.
	for (int i = 0; i < 32; ++i) {
		if ( mask & (1U << i)) {
			std::cout << " process occupied slot " << i << "\n";
		}
    	}		

}

void process_tile(uint32_t occupancy_mask)
{
	Path p = choose_path(occupancy_mask);

	if ( p == Path::Sparse) {
		process_sparse(occupancy_mask);
	} else if ( p == Path::Dense) {
		process_dense(occupancy_mask);
	} else {
		std::cout << "Using mixed path\n";
	}	
}

int main()
{
	uint32_t high_occupancy = 0xFFFFFFF0; // 
	uint32_t low_occupancy  = 0x0000000F;

	process_tile(low_occupancy);
	process_tile(high_occupancy);

	return 0;

}


