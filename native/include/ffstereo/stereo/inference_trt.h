#pragma once
#include "ffstereo/backends/tensorrt.h"
#include <opencv2/core.hpp>
#include <cuda_fp16.h>
#include <array>
#include <functional>
#include "ffstereo/stereo/gpu_cloud.h"
#include <mutex>
#include <stdexcept>
#include <string>
#include "ffstereo/stereo/threshold_map.h"
#include <unordered_map>

namespace ffstereo {
struct StereoConfig {
  std::string model = "ffs";  // ffs: feature/GWC/post; las: one LAS2-H engine.
  int max_disp = 192;
  int cv_group = 8;
  bool normalize_gwc = true;
  int height = 768;
  int width = 1024;
  bool enable_timing = false;
  bool enable_post_cuda_graph = false;
};
using StageTensors = std::unordered_map<std::string, cv::Mat>;
using StageTimings = std::unordered_map<std::string, double>;

class StereoTRT {
 public:
  StereoTRT(const std::string& feature_engine_path, const std::string& post_engine_path,
            const StereoConfig& config = StereoConfig{}, int device_id = 0);
  ~StereoTRT() noexcept;
  StereoTRT(const StereoTRT&) = delete;
  StereoTRT& operator=(const StereoTRT&) = delete;

  // No resize/padding: exact CPU BGR uint8 [H,W,3] per StereoConfig. Output owns its storage.
  void infer(const cv::Mat& left, const cv::Mat& right, cv::Mat& disparity);
  // Optional, expensive FP32 CPU snapshots: all feature outputs, rounded GWC,
  // and disp (NCHW). Nothing is written to disk; no Torch dependency.
  void infer_with_diagnostics(const cv::Mat& left, const cv::Mat& right, cv::Mat& disparity,
                              StageTensors& snapshots, StageTimings* timings = nullptr);
  void configure_gpu_cloud(const float* maps, const uint8_t* masks, const GpuCloudConfig& config);
  cv::Mat infer_nv12_cloud(const uint8_t* left, size_t left_size,
                           const std::array<int, 4>& left_layout, const uint8_t* right,
                           size_t right_size, const std::array<int, 4>& right_layout,
                           const std::function<void(const cv::Mat&)>& image_ready = {},
                           bool device_inputs = false);
  void enable_gpu_fusion_outputs();
  void configure_threshold_map(int side, double resolution, double minimum, double maximum,
                               double ttl);
  void set_threshold_map_pose(const std::array<double, 30>& pose);
  cv::Mat threshold_map_snapshot() const;
  cv::Mat threshold_map_occupancy() const;
  cv::Mat threshold_map_statistics() const;
  cv::Mat gpu_fusion_depth() const;
  cv::Mat gpu_fusion_bgr() const;
  cv::Mat validate_gpu_pre(const uint8_t* raw, size_t bytes, const std::array<int, 4>& layout,
                           int eye = 0);
  cv::Mat validate_gpu_post(const float* disparity, const uint8_t* bgr);
  cv::Mat gpu_validation_points() const;
  int gpu_removed() const;
  StageTimings last_timings_ms() const;
  const TrtEngine& feature_engine() const {
    return *feature_engine_;
  }
  const TrtEngine& post_engine() const {
    if (!post_engine_)
      throw std::logic_error("LAS2-H has no post engine");
    return *post_engine_;
  }

  bool is_las() const {
    return config_.model == "las";
  }

 private:
  void validate_contract();
  void allocate_buffers();
  void allocate(const std::string& name, size_t bytes);
  void release() noexcept;
  void infer_impl(const cv::Mat& left, const cv::Mat& right, cv::Mat& disparity,
                  StageTensors* snapshots, StageTimings* timings,
                  const std::function<void()>& prepare = {},
                  const std::function<void(const float*)>& finish = {});
  void preprocess(const cv::Mat& image, const std::string& name, uint8_t* host);
  void* convert(const std::string& buffer, const void* source, nvinfer1::DataType source_dtype,
                nvinfer1::DataType target_dtype, size_t count);
  void snapshot(StageTensors& snapshots, const std::string& name, const void* source,
                nvinfer1::Dims shape, nvinfer1::DataType dtype);

  std::unique_ptr<TrtEngine> feature_engine_, post_engine_;
  std::unique_ptr<GpuCloud> gpu_cloud_;
  std::unique_ptr<ThresholdMap> threshold_map_;
  bool map_frame_enabled_ = false;
  StereoConfig config_;
  int device_id_ = 0;
  cudaStream_t stream_ = nullptr;
  std::unordered_map<std::string, void*> buffers_;
  std::unordered_map<std::string, size_t> capacities_;
  uint8_t* image_host_ = nullptr;  // Pinned, two slots; survives asynchronous upload.
  float* disparity_host_ = nullptr;
  std::array<cudaEvent_t, 8> events_{};
  mutable std::mutex mutex_;  // Serialize context/buffer access, including GIL-free calls.
  StageTimings timings_;
  bool failed_ = false;  // Do not reuse a context after a CUDA/TRT execution error.
};
}  // namespace ffstereo
