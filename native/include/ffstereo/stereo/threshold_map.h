#pragma once
#include <cuda_runtime_api.h>
#include <array>
#include <memory>
#include <opencv2/core.hpp>

namespace ffstereo {
// Experimental threshold mapping. One producer owns the map and its inference
// stream. Device point/counter storage is borrowed only during enqueue().
class ThresholdMap {
 public:
  ThresholdMap(int capacity, int side, double resolution, double minimum_height,
               double maximum_height, double ttl);
  ~ThresholdMap() noexcept;
  ThresholdMap(const ThresholdMap&) = delete;
  ThresholdMap& operator=(const ThresholdMap&) = delete;
  void set_pose(const std::array<double, 30>& pose);
  void enqueue(const void* points, const int* count, cudaStream_t stream);
  void validate_points(const float* points, int count, const std::array<double, 30>& pose);
  cv::Mat snapshot() const;
  cv::Mat occupancy() const;
  cv::Mat statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace ffstereo
