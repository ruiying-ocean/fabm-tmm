cmake_minimum_required(VERSION 3.16)
project(tmm_cpp LANGUAGES CXX)

add_library(tmm_cpp SHARED transport.cpp)
set_target_properties(tmm_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
    LIBRARY_OUTPUT_DIRECTORY "${TMM_CPP_DIR}")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tmm_cpp PRIVATE -ffp-contract=off)
endif()
