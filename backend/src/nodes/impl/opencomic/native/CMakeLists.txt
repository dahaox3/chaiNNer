cmake_minimum_required(VERSION 3.24)
project(opencomic_halftone LANGUAGES C CXX)
if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Build the OpenComic halftone worker with MSVC for 64-bit Windows.")
endif()

find_package(Vulkan REQUIRED)
find_program(GLSL_COMPILER NAMES glslangValidator glslang HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
# Use the same NCNN revision and Vulkan features as opencomic-ai-bin 1.6.4.
include(FetchContent)
set(NCNN_VULKAN ON CACHE BOOL "")
set(NCNN_VULKAN_ONLINE_SPIRV ON CACHE BOOL "")
set(NCNN_SIMPLEVK OFF CACHE BOOL "")
set(NCNN_BUILD_WITH_STATIC_CRT ON CACHE BOOL "")
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "")
foreach(option INT8 INSTALL_SDK BUILD_TOOLS BUILD_BENCHMARK BUILD_EXAMPLES BUILD_TESTS)
    set(NCNN_${option} OFF CACHE BOOL "")
endforeach()
FetchContent_Declare(ncnn
    GIT_REPOSITORY https://github.com/Tencent/ncnn.git
    GIT_TAG a0d9f3707475de3ccb9274b7166f7c09e020d4b2
    GIT_SUBMODULES glslang
    GIT_SUBMODULES_RECURSE OFF
)
FetchContent_MakeAvailable(ncnn)

# Compress the final RGB8 image without a runtime DLL dependency.
set(LIBDEFLATE_BUILD_SHARED_LIB OFF CACHE BOOL "")
set(LIBDEFLATE_BUILD_GZIP OFF CACHE BOOL "")
set(LIBDEFLATE_BUILD_TESTS OFF CACHE BOOL "")
FetchContent_Declare(libdeflate
    GIT_REPOSITORY https://github.com/ebiggers/libdeflate.git
    GIT_TAG 96836d7d9d10e3e0d53e6edb54eb908514e336c4 # v1.24
)
FetchContent_MakeAvailable(libdeflate)

function(compile_shader input output)
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${output}.spv.h"
        COMMAND "${GLSL_COMPILER}" -V -x ${ARGN} -o "${CMAKE_CURRENT_BINARY_DIR}/${output}.spv.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/${input}.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${input}.comp" VERBATIM)
endfunction()
compile_shader(gather gather)
compile_shader(scatter scatter)
compile_shader(scatter mask -DOPENCOMIC_MASK=1)
compile_shader(mask-histogram histogram)
compile_shader(mask-components components)
compile_shader(fused-block gate)
compile_shader(fused-block residual -DRESIDUAL=1)
compile_shader(fused-block depthwise-gate -DDEPTHWISE_GATE=1)
compile_shader(winograd-input winograd-input)
compile_shader(winograd-input winograd-input-window -DOPENCOMIC_WINOGRAD_WINDOW=1)
compile_shader(winograd-output-window winograd-output-window)
compile_shader(channel-norm channel-norm --target-env vulkan1.1)
set(shader_headers
    "${CMAKE_CURRENT_BINARY_DIR}/gather.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/scatter.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/mask.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/histogram.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/components.spv.h")
set(block_headers "${CMAKE_CURRENT_BINARY_DIR}/gate.spv.h" "${CMAKE_CURRENT_BINARY_DIR}/residual.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/depthwise-gate.spv.h")
set(winograd_headers "${CMAKE_CURRENT_BINARY_DIR}/winograd-input.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/winograd-input-window.spv.h"
    "${CMAKE_CURRENT_BINARY_DIR}/winograd-output-window.spv.h")
set(norm_header "${CMAKE_CURRENT_BINARY_DIR}/channel-norm.spv.h")
add_executable(opencomic-halftone halftone.cpp rgb-png.cpp fused-block.cpp padded-convolution.cpp channel-norm.cpp
    ${shader_headers} ${block_headers} ${winograd_headers} ${norm_header})
set_source_files_properties(halftone.cpp PROPERTIES OBJECT_DEPENDS "${shader_headers}")
set_source_files_properties(fused-block.cpp PROPERTIES OBJECT_DEPENDS "${block_headers}")
set_source_files_properties(padded-convolution.cpp PROPERTIES OBJECT_DEPENDS "${winograd_headers}")
set_source_files_properties(channel-norm.cpp PROPERTIES OBJECT_DEPENDS "${norm_header}")
target_compile_features(opencomic-halftone PRIVATE cxx_std_17)
target_compile_options(opencomic-halftone PRIVATE /utf-8 /EHsc)
target_compile_definitions(opencomic-halftone PRIVATE NOMINMAX)
target_include_directories(opencomic-halftone PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${ncnn_SOURCE_DIR}/src/layer")
target_link_libraries(opencomic-halftone PRIVATE ncnn libdeflate::libdeflate_static Vulkan::Vulkan ole32 windowscodecs)
install(TARGETS opencomic-halftone RUNTIME DESTINATION . COMPONENT Halftone)
install(FILES "${ncnn_SOURCE_DIR}/LICENSE.txt" DESTINATION licenses RENAME ncnn.txt COMPONENT Halftone)
install(FILES "${ncnn_SOURCE_DIR}/glslang/LICENSE.txt" DESTINATION licenses RENAME glslang.txt COMPONENT Halftone)
install(FILES "${libdeflate_SOURCE_DIR}/COPYING" DESTINATION licenses RENAME libdeflate.txt COMPONENT Halftone)
