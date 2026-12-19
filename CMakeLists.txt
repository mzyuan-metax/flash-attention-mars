cmake_minimum_required( VERSION 3.16 )

project(mcflashAttn VERSION 1.0)

# This has to be initialized before the project() command appears
# Set the default of CMAKE_BUILD_TYPE to be release, unless user
# specifies with -D.  MSVC_IDE does not use CMAKE_BUILD_TYPE
if( NOT DEFINED CMAKE_CONFIGURATION_TYPES AND NOT DEFINED CMAKE_BUILD_TYPE )
  set( CMAKE_BUILD_TYPE Release CACHE STRING
    "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel." )
endif()

if( NOT DEFINED HPCC_PATH )
    message(FATAL_ERROR "HPCC_PATH is not defined.")
endif()

# Get environment variable FLASHATTN_BUILD_PROJECTS
set(ENV_FLASHATTN_BUILD_PROJECT $ENV{FLASHATTN_BUILD_PROJECTS})

# Clear cached variables for fresh start
unset(PROJECT_LIST CACHE)
unset(TARGET_ARCH_LIST CACHE)

if(DEFINED ENV{FLASHATTN_BUILD_PROJECTS})
    set(PROJECT_LIST ${ENV_FLASHATTN_BUILD_PROJECT} CACHE STRING "Value from environment variable FLASHATTN_BUILD_PROJECTS")
else()
    # Enable multi-architecture compilation by default
    set(PROJECT_LIST "C500:C600")
endif()

if(DEFINED PROJECT_LIST)
    string(REGEX REPLACE "([^:]+):" "\\1;" BUILT_PROJECT_LIST "${PROJECT_LIST}")
    string(REPLACE "\"" "" TARGET_ARCH_LIST "${BUILT_PROJECT_LIST}")
    list(LENGTH TARGET_ARCH_LIST TARGET_ARCH_LIST_LEN)
endif()

if(TARGET_ARCH_LIST_LEN EQUAL 1)
    list(GET TARGET_ARCH_LIST 0 ITEM)
    string(TOLOWER "${ITEM}" ARCH_LOWER)
    if(ARCH_LOWER STREQUAL "c600")
        add_definitions(-DHTCORE1500)
        set(HPCC_ARCH "htcore1500")
        message(STATUS "Set arch=htcore1500")
    else()
        # Set c500 as default single-architecture compilation target
        add_definitions(-DHTCORE1000)
        set(HPCC_ARCH "htcore1000")
        message(STATUS "Set arch=htcore1000")
    endif()
else()
    set(HPCC_ARCH "all")
    message (STATUS "Set arch=htcore1000,htcore1500")
endif()

option(BUILD_WITH_CPP    "Build cpp library" true)
option(BUILD_WITH_KERNEL "Build kernel"      true)
option(FAST_BUILD        "Fast build"        OFF)
option(GEN_KERNEL        "Generate kernel"   OFF)

message(STATUS "BUILD_WITH_CPP:${BUILD_WITH_CPP}")
message(STATUS "BUILD_WITH_KERNEL:${BUILD_WITH_KERNEL}")
message(STATUS "FAST_BUILD:${FAST_BUILD}")
message(STATUS "GEN_KERNEL:${GEN_KERNEL}")

# set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CMAKE_COMMAND} -E time")
# set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "../compile_time.sh")

set(CMAKE_C_COMPILER ${HPCC_PATH}/tools/cu-bridge/bin/cucc)
set(CMAKE_CXX_COMPILER ${HPCC_PATH}/tools/cu-bridge/bin/cucc)
set(CMAKE_PREFIX_PATH ${PREBUILT})
message(STATUS "CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH}")

add_compile_options(-w)
add_compile_options(-Wno-format)
add_compile_options(-x hpcc)
add_compile_options(--compiler-options -fPIC)
add_compile_options(-O3)
add_compile_options(-std=c++17)
add_compile_options(--expt-relaxed-constexpr)
add_compile_options(--expt-extended-lambda)
add_compile_options(--use_fast_math)
add_compile_options(-fno-strict-aliasing)
add_compile_options("SHELL:-mllvm -marsgpu-inlinescope=50")
add_compile_options("SHELL:-mllvm -marsgpu-disable-bsm-offset=0")
add_compile_options(-Xclang -menable-no-nans)
add_compile_options("SHELL:-gencode arch=compute_80,code=sm_80")
add_compile_options("SHELL:-gencode arch=compute_90,code=sm_90")
add_compile_options("SHELL:-mllvm -marsgpu-enable-promote-kernel-arguments")

add_compile_options("SHELL:-mllvm -marsgpu-const-KArgs-LDU=1")
add_compile_options("SHELL:-mllvm -marsgpu-enable-gvn-loadclobber=false")
add_compile_options("SHELL:-mllvm -marsgpu-enable-unorder-dispatch")
add_compile_options("SHELL:-mllvm -marsgpu-disable-early-vector-combine=true")
add_compile_options("SHELL:-mllvm -marsgpu-llvm19-inline-max-bb=2000")
add_compile_options("SHELL:-mllvm -marsgpu-preisel-simplifycfg=true")

add_compile_definitions(EXPORT_LIB)
add_compile_definitions(USE_HPCC)
add_compile_definitions(NV_ARCH_A100)
add_compile_definitions(__FAST_HALF_CVT__)
add_compile_definitions(__MERGE_LDS_B64)

if(NOT DEFINED HDIM)
    set(HDIM 0)
endif()

if(NOT DEFINED FA_TYPE)
    set(FA_TYPE "ALL")
endif()
message(STATUS "HDIM=${HDIM},FA_TYPE=${FA_TYPE}")

STRING(TOUPPER "${FA_TYPE}" FA_TYPE_UPPER)

if(${HDIM} STREQUAL "0" AND NOT ${FA_TYPE_UPPER} STREQUAL "ALL")
    MESSAGE(STATUS "Setting DTYPE to ALL because HDIM is 0")
    set(FA_TYPE_UPPER "ALL")
endif()

if (${FA_TYPE_UPPER} STREQUAL "ALL")
    add_compile_definitions(FA_DTYPE_ALL)
elseif (${FA_TYPE_UPPER} STREQUAL "FP16")
    add_compile_definitions(FA_DTYPE_FP16)
elseif (${FA_TYPE_UPPER} STREQUAL "BF16")
    add_compile_definitions(FA_DTYPE_BF16)
else()
    MESSAGE(FATAL_ERROR "FA_TYPE is ${FA_TYPE}, which is not ALL, FP16, or BF16")
endif()

if(NOT HDIM STREQUAL "0")
    add_compile_definitions(HDIM_CONFIG=${HDIM})
    add_compile_definitions(HDIM_${HDIM})
else()
    add_compile_definitions(HDIM_ALL)
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/capi
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_api
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_dispatch
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_global
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_kernel/feature
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_kernel/fwd_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_kernel/bwd_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_kernel/kernel_traits
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/flash_run
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_attn/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/common
    ${HPCC_PATH}/tools/cu-bridge/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/hctlass/include
)

include(./cmake/build_flash_attn.cmake)

if (BUILD_WITH_KERNEL)

    STRING(TOLOWER "${FA_TYPE}" FA_TYPE_LOWER)

    if(FAST_BUILD AND GEN_KERNEL)
        execute_process(
            COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_generator.sh capi ${HDIM} ${FA_TYPE_LOWER} ${HPCC_ARCH}
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            RESULT_VARIABLE result
            OUTPUT_VARIABLE output
            ERROR_VARIABLE error
        )

        if(NOT result EQUAL 0)
            message(ERROR ": Generate kernel files failed, output:\n${error}")
        endif()
    endif()

    build_flash_attn_host(hcFlashAttnHostStatic)
    if(${HPCC_ARCH} STREQUAL "htcore1000")
        build_flash_attn_kernel(hcFlashAttnKernelHtcore1000Static "htcore1000" ${HDIM} ${FA_TYPE})
        target_compile_options(hcFlashAttnKernelHtcore1000Static PRIVATE --offload-arch=htcore1000)
    elseif (${HPCC_ARCH} STREQUAL "htcore1500")
        build_flash_attn_kernel(hcFlashAttnKernelHtcore1500Static "htcore1500" ${HDIM} ${FA_TYPE})
        target_compile_options(hcFlashAttnKernelHtcore1500Static PRIVATE --offload-arch=htcore1500)
    elseif (${HPCC_ARCH} STREQUAL "all")
        build_flash_attn_kernel(hcFlashAttnKernelHtcore1000Static "htcore1000" ${HDIM} ${FA_TYPE})
        build_flash_attn_kernel(hcFlashAttnKernelHtcore1500Static "htcore1500" ${HDIM} ${FA_TYPE})
        target_compile_options(hcFlashAttnKernelHtcore1000Static PRIVATE --offload-arch=htcore1000)
        target_compile_options(hcFlashAttnKernelHtcore1500Static PRIVATE --offload-arch=htcore1500)
    else()
        message(FATAL_ERROR "the arch ${HPCC_ARCH} is not supported")
    endif()
endif()

# build cpp so , will be closed when start from setup
if(BUILD_WITH_CPP)

    file(GLOB CAPI_SRC "csrc/capi/src/*.cpp")

    add_library(hcFlashAttn SHARED  ${CAPI_SRC})

    target_link_directories(
        hcFlashAttn PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
        ${HPCC_PATH}/lib
        ${CMAKE_CURRENT_SOURCE_DIR}/build_kernel
    )
    target_link_libraries(hcFlashAttn
                            -Wl,--whole-archive
                            hcFlashAttnHostStatic
                            -Wl,--no-whole-archive
                            hcblas
                            yaml-cpp)
    if(${HPCC_ARCH} STREQUAL "htcore1000")
        target_link_libraries(hcFlashAttn
                            -Wl,--whole-archive
                            hcFlashAttnKernelHtcore1000Static
                            -Wl,--no-whole-archive)
        message(STATUS "htcore1000 static lib is linked")
    elseif (${HPCC_ARCH} STREQUAL "htcore1500")
        target_link_libraries(hcFlashAttn
                            -Wl,--whole-archive
                            hcFlashAttnKernelHtcore1500Static
                            -Wl,--no-whole-archive)
        message(STATUS "htcore1500 static lib is linked")
    elseif (${HPCC_ARCH} STREQUAL "all")
        target_link_libraries(hcFlashAttn
                            -Wl,--whole-archive
                            hcFlashAttnKernelHtcore1000Static
                            hcFlashAttnKernelHtcore1500Static
                            -Wl,--no-whole-archive)
        message(STATUS "htcore1500 and htcore 1500 static lib is linked")
    endif()



    set_target_properties(hcFlashAttn PROPERTIES
                        INSTALL_RPATH "$ORIGIN;$ORIGIN/../../lib;$ORIGIN/../../lib64;$ORIGIN/../lib64"
    )

    target_link_options(hcFlashAttn PRIVATE "-T${CMAKE_SOURCE_DIR}/a.lds")
    target_link_options(hcFlashAttn PRIVATE "-nodefaultrpath")

    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc/capi/flash_attn.h DESTINATION include/flash_attn
    )

    install(TARGETS hcFlashAttn LIBRARY DESTINATION lib)
    # set cpack using param
    set( LIBRARY_NAME hcflashattn )
    include (cmake/CPack.cmake)

endif(BUILD_WITH_CPP)
