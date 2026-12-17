#pragma once
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <opencv2/core.hpp>
#include <memory>
#include <vector>
#include <limits>

namespace nanobind {
namespace detail {

template <>
struct type_caster<cv::Mat> {
  NB_TYPE_CASTER(cv::Mat, const_name("numpy.ndarray"))
  // No forcecast, GPU pointers, scalars, stride reinterpretation or temporary
  // ndarray owners. Keep the source's ndarray handle alive through the call.
  using Input = ndarray<nanobind::numpy, const uint8_t, nanobind::ndim<3>, nanobind::c_contig,
                        nanobind::device::cpu>;
  Input input;
  bool from_python(handle source, uint8_t, cleanup_list*) noexcept {
    try {
      // Own a snapshot before releasing the GIL. Callers may mutate their
      // ndarray concurrently; queued CUDA work never retains borrowed storage.
      // Only the uint8/C-contiguous/3-channel CPU contract applies here; the exact
      // per-ABI height/width gate lives in StereoTRT::validate_image (StereoConfig).
      if (!nanobind::try_cast(source, input, false) || !input.data() || input.shape(2) != 3)
        return false;
      value = cv::Mat(static_cast<int>(input.shape(0)), static_cast<int>(input.shape(1)), CV_8UC3,
                      const_cast<uint8_t*>(input.data()), static_cast<size_t>(input.shape(1)) * 3)
                  .clone();
      return true;
    } catch (...) {
      return false;
    }
  }

  static handle from_cpp(const cv::Mat& matrix, rv_policy, cleanup_list*) noexcept {
    try {
      if (matrix.empty())
        return nanobind::none().release();
      if (matrix.depth() != CV_32F || matrix.channels() != 1)
        throw std::invalid_argument("Native output must be CPU float32, single-channel");
      // Header copy shares owned OpenCV storage; external storage must be cloned.
      auto storage =
          std::make_unique<cv::Mat>(matrix.isContinuous() && matrix.u ? matrix : matrix.clone());
      std::vector<size_t> shape;
      std::vector<int64_t> strides;
      for (int i = 0; i < storage->dims; ++i) {
        shape.push_back(static_cast<size_t>(storage->size[i]));
        strides.push_back(static_cast<int64_t>(storage->step[i] / sizeof(float)));
      }
      nanobind::capsule owner(storage.get(),
                              [](void* ptr) noexcept { delete static_cast<cv::Mat*>(ptr); });
      cv::Mat* held = storage.release();
      ndarray<nanobind::numpy, float, nanobind::device::cpu> array(
          reinterpret_cast<float*>(held->data), shape.size(), shape.data(), owner, strides.data());
      return nanobind::cast(array, rv_policy::reference).release();
    } catch (const std::exception& error) {
      PyErr_SetString(PyExc_RuntimeError, error.what());
      return handle();
    } catch (...) {
      PyErr_SetString(PyExc_RuntimeError, "Cannot create owning NumPy disparity/snapshot");
      return handle();
    }
  }
};
}  // namespace detail
}  // namespace nanobind
