cmake_minimum_required(VERSION 3.10)
project(satori LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

file(GLOB PROJECT_SRCS src/*)
file(GLOB IMGUI_SRCS imgui/*.cpp imgui/*.h imgui/backends/imgui_impl_sdl3.* imgui/backends/imgui_impl_sdlrenderer3.*)
file(GLOB IMGUI_FILE_DLG_SRCS ImGuiFileDialog/ImGuiFileDialog*.*)

source_group("ImGui" FILES ${IMGUI_SRCS})
source_group("ImGuiFileDialog" FILES ${IMGUI_FILE_DLG_SRCS})

add_executable(${PROJECT_NAME} ${PROJECT_SRCS} ${IMGUI_SRCS} ${IMGUI_FILE_DLG_SRCS})

add_compile_definitions(_HAS_EXCEPTIONS=0 _CRT_SECURE_NO_WARNINGS _GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_ENABLE_EXPERIMENTAL)

if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
   target_compile_options(${PROJECT_NAME} PRIVATE "/EHs-" "/EHc-" "/GR-")
elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
   target_compile_options(${PROJECT_NAME} PRIVATE "-fno-exceptions" "-fno-rtti")
endif()

set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_STANDARD 23)
target_precompile_headers(${PROJECT_NAME} PRIVATE <vector> <string> <print> <memory> <SDL3/sdl.h> <glm/ext/matrix_clip_space.hpp> <glm/ext/matrix_transform.hpp> <glm/gtc/type_ptr.hpp>)
target_include_directories(${PROJECT_NAME} PRIVATE SDL/include imgui imgui/backends ImGuiFileDialog glm cgltf $ENV{EMBREE_SDK}/include $ENV{ONE_TBB_SDK}/include $ENV{OPTIX_PATH}/include $ENV{CUDA_PATH}/include)
target_link_directories(${PROJECT_NAME} PRIVATE $<IF:$<CONFIG:Debug>,${CMAKE_SOURCE_DIR}/SDL/build/Debug,> $<IF:$<CONFIG:MinSizeRel>,${CMAKE_SOURCE_DIR}/SDL/build/MinSizeRel,> $ENV{EMBREE_SDK}/lib/ $ENV{ONE_TBB_SDK}/lib/intel64/vc14 $ENV{CUDA_PATH}/lib/x64)
target_link_libraries(${PROJECT_NAME} PRIVATE SDL3-static version imm32 winmm embree4 cudart.lib $<IF:$<CONFIG:Debug>,tbb12_debug,> $<IF:$<CONFIG:MinSizeRel>,tbb12,>)

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD COMMAND python ${CMAKE_SOURCE_DIR}/build_optix.py ${CMAKE_SOURCE_DIR} $<CONFIG> $<TARGET_FILE_DIR:${PROJECT_NAME}>)