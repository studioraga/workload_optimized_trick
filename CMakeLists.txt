cmake_minimum_required(VERSION 3.24)

project(workload_optimized_trick
    VERSION 1.0.0
    DESCRIPTION "CPU and CUDA bitmap, occupancy-mask, sparse/dense-path, allocator, and active-lane optimization demos"
    LANGUAGES CXX
)

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_CPU "Build CPU C++ demos" ON)
option(BUILD_CUDA "Build CUDA GPU demos" ON)

# RTX 5060 Ti / Blackwell users should keep 120 when using a CUDA toolkit that supports sm_120.
# For other GPUs, override this at configure time, for example:
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures, for example 120 for RTX 5060 Ti / Blackwell" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

include(cmake/CompilerOptions.cmake)

function(add_cpu_demo target source_file)
    add_executable(${target} ${source_file})
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_apply_common_warnings(${target})
    if(BUILD_TESTING)
        add_test(NAME ${target} COMMAND ${target})
    endif()
endfunction()

function(add_cuda_demo target source_file)
    add_executable(${target} ${source_file})
    target_compile_features(${target} PRIVATE cxx_std_17)
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_apply_common_warnings(${target})
    if(BUILD_TESTING)
        add_test(NAME ${target} COMMAND ${target})
    endif()
endfunction()

if(BUILD_CPU)
    add_cpu_demo(cpu_01_low_high_occupancy_bitmap_cases
        src/cpu/1.low_high_occupancy_bitmap_cases.cpp)
    add_cpu_demo(cpu_02_occupancy_of_low_and_high_nibbles
        src/cpu/2.occupancy_of_low_and_high_nibbles.cpp)
    add_cpu_demo(cpu_03_choosing_sparse_vs_dense_path
        src/cpu/3.choosing_sparse_vs_dense_path.cpp)
    add_cpu_demo(cpu_04_checking_high_half_and_low_half_occupancy_separately
        src/cpu/4.checking_high-half_and_low-half_occupancy_separately.cpp)
    add_cpu_demo(cpu_05_memory_slot_allocator
        src/cpu/5.memory_slot_allocator.cpp)
    add_cpu_demo(cpu_06_gpu_style_active_lane_mask
        src/cpu/6.gpu-style_active_lane_mask.cpp)
endif()

if(BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_EXTENSIONS OFF)

        add_cuda_demo(gpu_01_low_high_occupancy_bitmap
            src/gpu/1.low_high_occupancy_bitmap_cuda.cu)
        add_cuda_demo(gpu_02_occupancy_of_low_and_high_nibbles
            src/gpu/2.occupancy_of_low_and_high_nibbles_cuda.cu)
        add_cuda_demo(gpu_03_choosing_sparse_vs_dense_path
            src/gpu/3.choosing_sparse_vs_dense_path_cuda.cu)
        add_cuda_demo(gpu_04_checking_high_low_occupancy
            src/gpu/4.checking_high_low_occupancy_cuda.cu)
        add_cuda_demo(gpu_05_memory_slot_allocator
            src/gpu/5.memory_slot_allocator_cuda.cu)
        add_cuda_demo(gpu_06_gpu_style_active_lane_mask
            src/gpu/6.gpu_style_active_lane_mask_cuda.cu)
    else()
        message(WARNING "BUILD_CUDA=ON, but no CUDA compiler was found. CPU demos will still build. Install CUDA or configure with -DBUILD_CUDA=OFF.")
    endif()
endif()
