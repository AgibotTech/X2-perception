set(LIB_PREFIX "ffstereo_")

add_library(${LIB_PREFIX}common SHARED utils/common.cc)
target_include_directories(${LIB_PREFIX}common PUBLIC ${INC_DIR})
target_link_libraries(${LIB_PREFIX}common PUBLIC spdlog::spdlog CUDA::cudart)

add_library(${LIB_PREFIX}gwc SHARED stereo/gwc_volume.cu)
target_include_directories(${LIB_PREFIX}gwc PUBLIC ${INC_DIR})
target_link_libraries(${LIB_PREFIX}gwc PUBLIC ${LIB_PREFIX}common CUDA::cudart)
# Preserve FP32 mul/add and HALF rounding points; never use --use_fast_math.
target_compile_options(${LIB_PREFIX}gwc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

add_library(${LIB_PREFIX}backends SHARED backends/tensorrt.cc)
target_include_directories(${LIB_PREFIX}backends PUBLIC ${INC_DIR})
target_link_libraries(
  ${LIB_PREFIX}backends PUBLIC ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY} ${LIB_PREFIX}common
                               CUDA::cudart CUDA::cuda_driver)
if(FFSTEREO_ENABLE_BUILDER)
  target_compile_definitions(${LIB_PREFIX}backends PRIVATE FFSTEREO_ENABLE_BUILDER=1)
  target_include_directories(${LIB_PREFIX}backends PRIVATE ${TENSORRT_ONNX_INCLUDE_DIR})
  target_link_libraries(${LIB_PREFIX}backends PRIVATE ${TENSORRT_ONNX_LIBRARY})
endif()

add_library(${LIB_PREFIX}trt SHARED stereo/inference_trt.cc stereo/gpu_cloud.cu
                                    stereo/threshold_map.cu)
target_compile_options(${LIB_PREFIX}trt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_include_directories(${LIB_PREFIX}trt PUBLIC ${INC_DIR})
target_link_libraries(
  ${LIB_PREFIX}trt PUBLIC ${LIB_PREFIX}gwc ${LIB_PREFIX}backends ${LIB_PREFIX}common ${OpenCV_LIBS}
                          Threads::Threads CUDA::cudart)
foreach(target ${LIB_PREFIX}common ${LIB_PREFIX}gwc ${LIB_PREFIX}backends ${LIB_PREFIX}trt)
  target_compile_definitions(${target} PRIVATE FFSTEREO_RUNTIME_ABI="${FFSTEREO_RUNTIME_ABI}")
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN")
endforeach()
install(
  TARGETS ${LIB_PREFIX}common ${LIB_PREFIX}gwc ${LIB_PREFIX}backends ${LIB_PREFIX}trt
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/ DESTINATION include)

if(FFSTEREO_BUILD_PYTHON)
  nanobind_add_module(ffstereo_trt_python python/bindings.cc)
  target_include_directories(ffstereo_trt_python PRIVATE ${INC_DIR}
                                                         "${CMAKE_CURRENT_SOURCE_DIR}/python")
  target_link_libraries(ffstereo_trt_python PRIVATE ${LIB_PREFIX}trt ${CMAKE_DL_LIBS})
  set_target_properties(ffstereo_trt_python PROPERTIES OUTPUT_NAME ffstereo_trt INSTALL_RPATH
                                                                                "$ORIGIN/../lib")
  install(TARGETS ffstereo_trt_python LIBRARY DESTINATION python)
  target_compile_definitions(
    ffstereo_trt_python PRIVATE FFSTEREO_RUNTIME_ABI="${FFSTEREO_RUNTIME_ABI}"
                                FFSTEREO_INSTALL_ROOT="${FFSTEREO_INSTALL_ROOT}")
endif()
