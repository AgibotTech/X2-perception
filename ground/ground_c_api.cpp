#include <patchwork/patchworkpp.h>
#include "ground_support.h"
#include <chrono>
#include <memory>
#include <stdexcept>

namespace {
struct Runtime {
  double height;
  patchwork::PatchWorkpp segmenter;
  static patchwork::Params parameters(double height) {
    if (!std::isfinite(height) || height < .2 || height > 3.)
      throw std::invalid_argument("invalid sensor height");
    patchwork::Params p;
    p.enable_RNR = false;
    p.sensor_height = height;
    p.min_range = .2;
    p.max_range = 10.;
    p.th_dist = .06;
    p.th_seeds = .10;
    p.uprightness_thr = .5;
    p.num_sectors_each_zone = {16, 16, 16, 16};
    return p;
  }
  explicit Runtime(double h) : height(h), segmenter(parameters(h)) {}
};
}  // namespace

extern "C" {
void* ffs_ground_create(double height) noexcept {
  try {
    return new Runtime(height);
  } catch (...) {
    return nullptr;
  }
}
void ffs_ground_destroy(void* handle) noexcept {
  delete static_cast<Runtime*>(handle);
}
int ffs_ground_run(void* handle, const float* xyz, int count, int8_t* labels,
                   double* elapsed_ms) noexcept {
  if (!handle || count < 0 || count > 1000000 || !elapsed_ms || (count && (!xyz || !labels)))
    return -1;
  try {
    auto start = std::chrono::steady_clock::now();
    auto& runtime = *static_cast<Runtime*>(handle);
    Eigen::MatrixXf cloud(count, 4);
    for (int i = 0; i < count; ++i) {
      for (int j = 0; j < 3; ++j) {
        if (!std::isfinite(xyz[i * 3 + j]))
          return -2;
        cloud(i, j) = xyz[i * 3 + j];
      }
      cloud(i, 3) = 1.f;
    }
    std::vector<int8_t> result(count, -1);
    if (count) {
      runtime.segmenter.estimateGround(cloud);
      auto ground = runtime.segmenter.getGroundIndices();
      auto nonground = runtime.segmenter.getNongroundIndices();
      for (int i = 0; i < ground.size(); ++i)
        result.at(ground(i)) = 0;
      for (int i = 0; i < nonground.size(); ++i)
        result.at(nonground(i)) = 1;
      requireGroundSupport(cloud, runtime.height, result);
      std::copy(result.begin(), result.end(), labels);
    }
    *elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return 0;
  } catch (...) {
    return -3;
  }
}
}

extern "C" int ffs_ground_surface(const float*, const int8_t*, const int32_t*, int, int, double,
                                  double, double, double, float*, int8_t*, int8_t*) noexcept;
extern "C" int ffs_ground_surface_cuda(const float*, const int8_t*, const int32_t*, int, int,
                                       double, double, double, double, float*, int8_t*,
                                       int8_t*) noexcept;

// One GIL-free call covers relative coordinates, segmentation, grid adaptation
// and label counts. Patchwork++ and its ground-support policy are unchanged.
extern "C" int ffs_ground_estimate(void* handle, const float* xyz, const int32_t* keys, int count,
                                   int n, const double* translation, double resolution,
                                   double radius, double max_slope, double max_roughness,
                                   float* output, int8_t* state, int8_t* raw, int32_t* counts,
                                   double* native_ms, int use_cuda) noexcept {
  if (!handle || !translation || !counts || !native_ms || count < 0 || count > 1000000 ||
      (count && (!xyz || !keys)))
    return -1;
  try {
    std::vector<float> relative(count * 3);
    std::vector<int8_t> labels(count, -1);
    for (int k = 0; k < count; ++k)
      for (int a = 0; a < 3; ++a)
        relative[k * 3 + a] = xyz[k * 3 + a] - static_cast<float>(translation[a]);
    int status = ffs_ground_run(handle, relative.data(), count, labels.data(), native_ms);
    if (status)
      return status;
    counts[0] = counts[1] = counts[2] = 0;
    for (int8_t label : labels)
      ++counts[label == 0 ? 0 : (label == 1 ? 1 : 2)];
    auto surface = use_cuda ? ffs_ground_surface_cuda : ffs_ground_surface;
    return surface(xyz, labels.data(), keys, count, n, resolution, radius, max_slope, max_roughness,
                   output, state, raw);
  } catch (...) {
    return -3;
  }
}
