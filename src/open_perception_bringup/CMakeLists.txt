cmake_minimum_required(VERSION 3.22)
project(open_perception_bringup)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(Eigen3 REQUIRED)
ament_python_install_package(open_perception)
ament_get_python_install_dir(PYTHON_INSTALL_DIR)
get_filename_component(FFS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()
if(NOT OpenCV_DIR AND EXISTS "/usr/local/lib/cmake/opencv4/OpenCVConfig.cmake")
  set(OpenCV_DIR
      "/usr/local/lib/cmake/opencv4"
      CACHE PATH "AIMDK OpenCV 4.8")
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# Build the existing CUDA implementation into this ROS package's install prefix.
set(FFSTEREO_ALLOW_EXTERNAL_INSTALL
    ON
    CACHE BOOL "Allow colcon's install prefix" FORCE)
set(FFSTEREO_RUNTIME_ABI
    "open-perception-stereo-selectable-640x288-v1"
    CACHE STRING "640x288 ABI" FORCE)
set(FFSTEREO_ENABLE_BUILDER
    OFF
    CACHE BOOL "Runtime only; reuse supplied engines" FORCE)
set(FFSTEREO_BUILD_PYTHON
    ON
    CACHE BOOL "Build Python extension" FORCE)
add_subdirectory("${FFS_ROOT}/native" "${CMAKE_CURRENT_BINARY_DIR}/native")

set(RUNTIME_DEST "share/${PROJECT_NAME}/runtime")
install(
  FILES "${FFS_ROOT}/live/stereo_node.py"
        "${FFS_ROOT}/live/stereo_options.py"
        "${FFS_ROOT}/live/camera_roi.py"
        "${FFS_ROOT}/live/stereo_geometry.py"
        "${FFS_ROOT}/live/stereo_preprocess.py"
        "${FFS_ROOT}/live/gpu_pipeline.py"
        "${FFS_ROOT}/live/threshold_map.py"
        "${FFS_ROOT}/live/threshold_map_ipc.py"
        "${FFS_ROOT}/live/latest_slot.py"
        "${FFS_ROOT}/live/grid_ground.py"
        "${FFS_ROOT}/live/grid_elevation.py"
  DESTINATION "${RUNTIME_DEST}/live")
install(FILES "${FFS_ROOT}/live/camera/stereo_capture.py" DESTINATION "${RUNTIME_DEST}/live/camera")
install(FILES "${FFS_ROOT}/python/stereo_predictor.py" "${FFS_ROOT}/python/ffs_predictor.py"
              "${FFS_ROOT}/python/las_predictor.py" DESTINATION "${RUNTIME_DEST}/python")
install(FILES "${FFS_ROOT}/tools/process_guard.py" DESTINATION "${RUNTIME_DEST}/tools")
install(
  FILES "${FFS_ROOT}/engines/feature_runner_fp16.engine"
        "${FFS_ROOT}/engines/post_runner_fp16.engine" "${FFS_ROOT}/engines/engine_report.json"
        "${FFS_ROOT}/engines/las2_h_fp16.engine" "${FFS_ROOT}/engines/las2h_manifest.json"
  DESTINATION "${RUNTIME_DEST}/engines")
install(FILES "${FFS_ROOT}/native/LICENSE.txt" "${FFS_ROOT}/THIRD_PARTY_NOTICES.md"
        DESTINATION "share/${PROJECT_NAME}")
install(FILES "${FFS_ROOT}/models/LICENSE" DESTINATION "share/${PROJECT_NAME}/licenses/ultralytics")
install(DIRECTORY "${FFS_ROOT}/licenses/" DESTINATION "share/${PROJECT_NAME}/licenses")
install(DIRECTORY launch config DESTINATION "share/${PROJECT_NAME}")
install(PROGRAMS scripts/stereo_node scripts/ffs_node DESTINATION "lib/${PROJECT_NAME}")
set(CMAKE_CUDA_ARCHITECTURES 87)
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
add_library(ffs_map_cuda SHARED "${FFS_ROOT}/ground/map_cuda.cu")
set_target_properties(ffs_map_cuda PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
target_compile_options(ffs_map_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(ffs_map_cuda PRIVATE CUDA::cudart)
install(TARGETS ffs_map_cuda LIBRARY DESTINATION "${PYTHON_INSTALL_DIR}/open_perception")
add_library(
  ffs_ground SHARED
  "${FFS_ROOT}/ground/ground_c_api.cpp" "${FFS_ROOT}/ground/ground_surface.cpp"
  "${FFS_ROOT}/ground/cpp/patchworkpp/src/patchworkpp.cpp"
  "${FFS_ROOT}/ground/cpp/common/src/plane_fit.cpp")
target_compile_features(ffs_ground PRIVATE cxx_std_20)
target_include_directories(ffs_ground PRIVATE "${FFS_ROOT}/ground/cpp/patchworkpp/include"
                                              "${FFS_ROOT}/ground/cpp/common/include")
target_link_libraries(ffs_ground PRIVATE Eigen3::Eigen ${OpenCV_LIBS} ffs_map_cuda)
set_target_properties(ffs_ground PROPERTIES INSTALL_RPATH "$ORIGIN")
target_include_directories(ffs_ground PRIVATE ${OpenCV_INCLUDE_DIRS})
install(TARGETS ffs_ground LIBRARY DESTINATION "${PYTHON_INSTALL_DIR}/open_perception")
install(FILES "${FFS_ROOT}/ground/LICENSE" DESTINATION "share/${PROJECT_NAME}/licenses/patchworkpp")
install(FILES "${FFS_ROOT}/models/yolo26n-seg.engine" DESTINATION "share/${PROJECT_NAME}/models")
install(PROGRAMS scripts/yolo_seg_node scripts/wait_for_inputs
        DESTINATION "lib/${PROJECT_NAME}")
find_path(NVBUF_INCLUDE_DIR nvbufsurface.h HINTS /usr/src/jetson_multimedia_api/include REQUIRED)
find_library(NVBUF_LIBRARY nvbufsurface HINTS /usr/lib/aarch64-linux-gnu/tegra REQUIRED)
add_library(ffs_camera_cuda SHARED "${FFS_ROOT}/ground/camera_cuda.cpp")
target_include_directories(ffs_camera_cuda PRIVATE ${NVBUF_INCLUDE_DIR})
target_compile_features(ffs_camera_cuda PRIVATE cxx_std_17)
target_link_libraries(ffs_camera_cuda PRIVATE CUDA::cudart CUDA::cuda_driver ${NVBUF_LIBRARY})
install(TARGETS ffs_camera_cuda LIBRARY DESTINATION "${RUNTIME_DEST}/live/camera")
install(FILES "${FFS_ROOT}/live/camera/device_capture.py" DESTINATION "${RUNTIME_DEST}/live/camera")
ament_package()
