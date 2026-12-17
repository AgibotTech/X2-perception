cmake_minimum_required(VERSION 3.22)

# Set before CUDA compiler detection; never infer desktop GPU architecture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES
      87
      CACHE STRING "Target Orin SM architecture")
endif()
project(
  ffstereo
  VERSION 1.0.0
  DESCRIPTION "Fast-FoundationStereo TensorRT runtime"
  LANGUAGES CXX CUDA)
# The standalone default uses the full-size reference ABI. The colcon package explicitly selects the
# shared 640x288 FFS / LAS2-H ABI.
set(FFSTEREO_RUNTIME_ABI
    "open-perception-1024x768-d192-i8-g8-v4"
    CACHE STRING "Runtime ABI identity; selected explicitly by the colcon package")
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX
      "${PROJECT_SOURCE_DIR}/install"
      CACHE PATH "Local native install" FORCE)
endif()
get_filename_component(FFSTEREO_INSTALL_ROOT "${CMAKE_INSTALL_PREFIX}" REALPATH)
get_filename_component(FFSTEREO_EXPECTED_INSTALL_ROOT "${PROJECT_SOURCE_DIR}/install" REALPATH)
option(FFSTEREO_ALLOW_EXTERNAL_INSTALL "Allow a ROS/colcon install prefix" OFF)
if(NOT FFSTEREO_ALLOW_EXTERNAL_INSTALL AND NOT FFSTEREO_INSTALL_ROOT STREQUAL
                                           FFSTEREO_EXPECTED_INSTALL_ROOT)
  message(FATAL_ERROR "Native runtime must install to its own native/install directory")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Offline discovery only: no FetchContent, ExternalProject, pip or auto downloads.
option(FFSTEREO_ENABLE_BUILDER "Include explicit FP32/FP16 ONNX engine builder" OFF)
option(FFSTEREO_BUILD_PYTHON "Build nanobind extension with installed Python 3.10/nanobind" ON)
set(TENSORRT_ROOT
    ""
    CACHE PATH "Installed TensorRT 10.7 prefix")
find_package(CUDAToolkit 12.6 REQUIRED)
if(NOT CUDAToolkit_VERSION VERSION_LESS 12.7)
  message(FATAL_ERROR "This runtime targets CUDA 12.6.x; found ${CUDAToolkit_VERSION}")
endif()
find_package(OpenCV REQUIRED COMPONENTS core)
find_package(spdlog REQUIRED)
find_package(Threads REQUIRED)
find_path(
  TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}
  PATH_SUFFIXES include include/aarch64-linux-gnu)
find_library(
  TENSORRT_LIBRARY nvinfer
  HINTS ${TENSORRT_ROOT}
  PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu)
find_library(
  TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
  HINTS ${TENSORRT_ROOT}
  PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu)
if(NOT TENSORRT_INCLUDE_DIR
   OR NOT TENSORRT_LIBRARY
   OR NOT TENSORRT_PLUGIN_LIBRARY)
  message(FATAL_ERROR "Installed TensorRT headers/library required; set TENSORRT_ROOT")
endif()
file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" TRT_MAJOR_LINE
     REGEX "^#define NV_TENSORRT_MAJOR +[0-9]+")
file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" TRT_MINOR_LINE
     REGEX "^#define NV_TENSORRT_MINOR +[0-9]+")
if(NOT TRT_MAJOR_LINE MATCHES "NV_TENSORRT_MAJOR +10([^0-9]|$)" OR NOT TRT_MINOR_LINE MATCHES
                                                                   "NV_TENSORRT_MINOR +7([^0-9]|$)")
  message(FATAL_ERROR "This runtime requires installed TensorRT 10.7.x")
endif()
if(FFSTEREO_ENABLE_BUILDER)
  find_path(
    TENSORRT_ONNX_INCLUDE_DIR NvOnnxParser.h
    HINTS ${TENSORRT_INCLUDE_DIR} ${TENSORRT_ROOT}
    PATH_SUFFIXES include)
  find_library(
    TENSORRT_ONNX_LIBRARY nvonnxparser
    HINTS ${TENSORRT_ROOT}
    PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu)
  if(NOT TENSORRT_ONNX_INCLUDE_DIR OR NOT TENSORRT_ONNX_LIBRARY)
    message(FATAL_ERROR "Builder requested but installed ONNX parser is missing")
  endif()
endif()
if(FFSTEREO_BUILD_PYTHON)
  find_package(
    Python 3.10 EXACT
    COMPONENTS Interpreter Development.Module
    REQUIRED)
  # An explicit nanobind_DIR supports offline user-site/custom installs without requiring them to be
  # visible to isolated Python. Otherwise query the module.
  if(NOT nanobind_DIR)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -I -m nanobind --cmake_dir
      OUTPUT_VARIABLE nanobind_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE NANOBIND_QUERY_RESULT)
    if(NOT NANOBIND_QUERY_RESULT EQUAL 0)
      message(
        FATAL_ERROR
          "Installed nanobind required; set -Dnanobind_DIR=/path/to/nanobind/cmake (no downloads)")
    endif()
  endif()
  find_package(nanobind CONFIG REQUIRED)
endif()
set(INC_DIR "${PROJECT_SOURCE_DIR}/include" "${TENSORRT_INCLUDE_DIR}" "${OpenCV_INCLUDE_DIRS}")
add_subdirectory(src)
