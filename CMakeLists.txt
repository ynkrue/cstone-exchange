cmake_minimum_required(VERSION 3.22)
project(global_sweep LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set(GROMACS_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extern/gromacs" CACHE PATH "GROMACS exaFMM checkout")
set(SPHEXA_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extern/sphexa" CACHE PATH "SPH-EXA checkout")
set(gromacs_include "${GROMACS_SOURCE_DIR}/src/external/exafmm/external/cornerstone-octree/include")
set(sphexa_include "${SPHEXA_SOURCE_DIR}/domain/include")

foreach(fork IN ITEMS gromacs sphexa)
    if(NOT EXISTS "${${fork}_include}/cstone/focus/octree_focus_mpi.hpp")
        message(FATAL_ERROR "Missing ${fork} Cornerstone headers in ${${fork}_include}")
    endif()
    foreach(driver IN ITEMS ${fork}.cpp ${fork}_gpu.cu)
        get_filename_component(name "${driver}" NAME_WE)
        set(target "test_global_exchange_${name}")
        if(name STREQUAL "gromacs")
            add_executable(${target} "test/test_global_exchange_${driver}")
            target_compile_options(${target} PRIVATE -Wall -Wextra)
        elseif(name STREQUAL "gromacs_gpu")
            add_executable(${target} "test/test_global_exchange_${driver}" test/device_vector.cu
                           "${gromacs_include}/cstone/primitives/primitives_gpu.cu")
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
        elseif(name STREQUAL "sphexa")
            add_executable(${target} "test/test_global_exchange_${driver}")
            target_compile_options(${target} PRIVATE -Wall -Wextra)
        elseif(name STREQUAL "sphexa_gpu")
            add_executable(${target} "test/test_global_exchange_${driver}"
                           "${sphexa_include}/cstone/cuda/device_vector.cu"
                           "${sphexa_include}/cstone/primitives/primitives_gpu.cu"
                           "${sphexa_include}/cstone/focus/source_center_gpu.cu"
                           "${SPHEXA_SOURCE_DIR}/ryoanji/src/ryoanji/nbody/upsweep_gpu.cu")
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
                                   $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
            target_compile_definitions(${target} PRIVATE CSTONE_HAVE_GPU_AWARE_MPI)
        else()
            add_library(${target} OBJECT "test/test_global_exchange_${driver}")
        endif()
        target_include_directories(${target} PRIVATE include "${${fork}_include}")
        if(fork STREQUAL "sphexa")
            target_include_directories(${target} PRIVATE "${SPHEXA_SOURCE_DIR}/ryoanji/src")
        endif()
        target_compile_features(${target} PRIVATE cxx_std_20 cuda_std_20)
        target_link_libraries(${target} PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)
    endforeach()
endforeach()
