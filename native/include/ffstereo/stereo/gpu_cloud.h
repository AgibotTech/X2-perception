#pragma once
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <array>
#include <cstdint>
#include <vector>

namespace ffstereo {
struct GpuCloudConfig {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  float fb = 0, near_m = .2f, far_m = 10.f, edge_tau = .05f;
  int stride = 4, edge_k = 3;
  bool edge_enabled = true, isolated_only = true;
};
// Fixed NV12 input and model output geometry. Map coordinates are OpenCV's quantized remap
// coordinates; masks and intrinsics are on the cropped 640x288 model grid. Allocation happens only
// at setup.
class GpuCloud {
 public:
  GpuCloud(const float* maps, const uint8_t* masks, const GpuCloudConfig& config,
           cudaStream_t stream);
  ~GpuCloud() noexcept;
  GpuCloud(const GpuCloud&) = delete;
  GpuCloud& operator=(const GpuCloud&) = delete;
  void prepare(const uint8_t* left, size_t left_size, const std::array<int, 4>& left_layout,
               const uint8_t* right, size_t right_size, const std::array<int, 4>& right_layout,
               float* left_chw, float* right_chw, cudaStream_t stream, bool device_inputs = false);
  cv::Mat download_prepared_bgr(cudaStream_t stream);
  void finish(const float* disparity, cudaStream_t stream, bool require_finite = true);
  cv::Mat points() const;  // owning Nx4 float32, rgb stored as packed uint32 bits
  void enable_fusion_outputs();
  cv::Mat fusion_depth() const;  // owning HxW float32 depth in metres, invalid pixels are NaN
  cv::Mat fusion_bgr() const;    // owning HxWx3 BGR rectified/cropped input image
  int removed() const;
  const void* device_points() const {
    return compact_;
  }
  const int* device_count() const {
    return counters_;
  }
  // Validation only: CPU cropped BGR640 bypasses camera preparation, but uses the SAME kernels.
  cv::Mat validate_post(const float* disparity, const uint8_t* bgr, cudaStream_t stream);
  cv::Mat validate_pre(const uint8_t* raw, size_t bytes, const std::array<int, 4>& layout,
                       cudaStream_t stream, int eye = 0);

 private:
  void* alloc(size_t bytes);
  void prepare_eye(const uint8_t*, size_t, const std::array<int, 4>&, int, float*, cudaStream_t,
                   bool device_input = false);
  void release() noexcept;
  GpuCloudConfig config_;
  bool require_finite_ = true;
  std::vector<void*> allocations_;
  float* maps_ = nullptr;
  uint8_t *masks_ = nullptr, *raw_ = nullptr, *bgr_ = nullptr, *rect_ = nullptr, *small_ = nullptr,
          *flags_ = nullptr;
  float *depth_ = nullptr, *validation_disp_ = nullptr;
  void *candidates_ = nullptr, *compact_ = nullptr, *select_temp_ = nullptr;
  size_t select_bytes_ = 0;
  int* counters_ = nullptr;
  float* host_points_ = nullptr;
  int* host_counters_ = nullptr;
  float* host_fusion_depth_ = nullptr;
  uint8_t* host_fusion_bgr_ = nullptr;
  bool fusion_outputs_enabled_ = false;
};
}  // namespace ffstereo
