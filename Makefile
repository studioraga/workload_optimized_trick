BUILD_DIR ?= build
BUILD_TYPE ?= Release
BUILD_CUDA ?= ON
CUDA_ARCH ?= 120
CTEST_OUTPUT_ON_FAILURE ?= 1

.PHONY: help configure build cpu gpu run-cpu run-gpu test clean distclean list

help:
	@echo "Targets:"
	@echo "  make configure     Configure CMake project"
	@echo "  make build         Build CPU and CUDA demos when CUDA is available"
	@echo "  make cpu           Build CPU-only demos"
	@echo "  make gpu           Build CUDA demos with CUDA_ARCH=$(CUDA_ARCH)"
	@echo "  make run-cpu       Run all CPU demos"
	@echo "  make run-gpu       Run all CUDA demos"
	@echo "  make test          Run CTest"
	@echo "  make clean         Build-tool clean"
	@echo "  make distclean     Remove build directory"
	@echo ""
	@echo "Examples:"
	@echo "  make cpu"
	@echo "  make gpu CUDA_ARCH=120"
	@echo "  make build BUILD_CUDA=OFF"

configure:
	cmake -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DBUILD_CUDA=$(BUILD_CUDA) \
		-DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR) -j$$(nproc)

cpu:
	cmake -S . -B $(BUILD_DIR)-cpu \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DBUILD_CPU=ON \
		-DBUILD_CUDA=OFF
	cmake --build $(BUILD_DIR)-cpu -j$$(nproc)

gpu:
	cmake -S . -B $(BUILD_DIR)-gpu \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DBUILD_CPU=ON \
		-DBUILD_CUDA=ON \
		-DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)
	cmake --build $(BUILD_DIR)-gpu -j$$(nproc)

run-cpu: cpu
	./scripts/run_cpu.sh $(BUILD_DIR)-cpu/bin

run-gpu: gpu
	./scripts/run_gpu.sh $(BUILD_DIR)-gpu/bin

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	cmake --build $(BUILD_DIR) --target clean || true

distclean:
	rm -rf $(BUILD_DIR) $(BUILD_DIR)-cpu $(BUILD_DIR)-gpu

list:
	@find src -type f | sort
