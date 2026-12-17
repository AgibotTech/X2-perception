#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int ffs_cuda_ground_geometry(const float*, int, double, float*, float*) noexcept;

// Inputs already use GridGeometry's exact NumPy rounding and in-map selection.
// Output planes: height, confidence, slope, roughness, step; row-major.
static int ground_surface(const float* xyz, const int8_t* labels, const int32_t* keys, int count,
                          int n, double resolution, double radius_m, double max_slope,
                          double max_roughness, float* output, int8_t* state, int8_t* raw,
                          bool cuda_geometry) noexcept {
  if (count < 0 || n < 1 || n > 512 || resolution <= 0 || !output || !state || !raw ||
      (count && (!xyz || !labels || !keys)))
    return -1;
  try {
    const int cells = n * n;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::fill(output, output + cells * 5, nan);
    float *height = output, *confidence = output + cells, *slope = output + cells * 2,
          *rough = output + cells * 3, *step = output + cells * 4;
    std::fill(confidence, confidence + cells, 0.f);
    std::fill(state, state + cells, int8_t(-1));
    std::fill(raw, raw + cells, int8_t(-1));
    std::vector<int> ground, all(count);
    for (int k = 0; k < count; ++k) {
      if (keys[k] < 0 || keys[k] >= cells || !std::isfinite(xyz[k * 3 + 2]))
        return -2;
      all[k] = k;
      if (labels[k] == 0)
        ground.push_back(k);
    }
    auto less = [&](int a, int b) {
      if (keys[a] != keys[b])
        return keys[a] < keys[b];
      if (xyz[a * 3 + 2] != xyz[b * 3 + 2])
        return xyz[a * 3 + 2] < xyz[b * 3 + 2];
      return a < b;  // NumPy stable lexsort tie rule
    };
    std::sort(ground.begin(), ground.end(), less);
    for (size_t b = 0; b < ground.size();) {
      size_t e = b + 1;
      while (e < ground.size() && keys[ground[e]] == keys[ground[b]])
        ++e;
      int cell = keys[ground[b]];
      height[cell] = xyz[ground[b + size_t(std::floor((e - b - 1) * .2))] * 3 + 2];
      confidence[cell] = 1.f;
      step[cell] = 0.f;
      b = e;
    }
    if (cuda_geometry) {
      if (ffs_cuda_ground_geometry(height, n, resolution, slope, rough))
        return -4;
    } else {
      cv::Mat valid(n, n, CV_64F), z(n, n, CV_64F), dx(5, 5, CV_64F), dy(5, 5, CV_64F);
      for (int c = 0; c < cells; ++c) {
        valid.ptr<double>()[c] = confidence[c] >= 1;
        z.ptr<double>()[c] = std::isfinite(height[c]) ? height[c] : 0.;
      }
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) {
          dx.at<double>(i, j) = (i - 2) * resolution;
          dy.at<double>(i, j) = (j - 2) * resolution;
        }
      auto filt = [](const cv::Mat& v, const cv::Mat& kernel) {
        cv::Mat o;
        cv::filter2D(v, o, -1, kernel, cv::Point(-1, -1), 0, cv::BORDER_CONSTANT);
        return o;
      };
      cv::Mat ones = cv::Mat::ones(5, 5, CV_64F), cnt = filt(valid, ones), sx = filt(valid, dx),
              sy = filt(valid, dy), sz = filt(z, ones);
      cv::Mat sxx = filt(valid, dx.mul(dx)), syy = filt(valid, dy.mul(dy)),
              sxy = filt(valid, dx.mul(dy));
      cv::Mat sxz = filt(z, dx), syz = filt(z, dy), szz = filt(z.mul(z), ones);
      for (int c = 0; c < cells; ++c) {
        double count = cnt.ptr<double>()[c], safe = std::max(count, 1.);
        double x = sx.ptr<double>()[c], y = sy.ptr<double>()[c], v = sz.ptr<double>()[c];
        double xx = sxx.ptr<double>()[c] - x * x / safe, yy = syy.ptr<double>()[c] - y * y / safe,
               xy = sxy.ptr<double>()[c] - x * y / safe;
        double xz = sxz.ptr<double>()[c] - x * v / safe, yz = syz.ptr<double>()[c] - y * v / safe,
               det = xx * yy - xy * xy;
        if (count >= 6 && det > 1e-8) {
          double ax = (xz * yy - yz * xy) / det, ay = (yz * xx - xz * xy) / det;
          double variance = (szz.ptr<double>()[c] - v * v / safe - ax * xz - ay * yz) / safe;
          slope[c] = std::atan(std::hypot(ax, ay)) * 180. / std::acos(-1.);
          rough[c] = std::sqrt(std::max(variance, 0.));
        }
      }
    }
    if (!ground.empty()) {
      cv::Mat mask(n, n, CV_8U), distance, nearest;
      std::vector<int> sources;
      for (int c = 0; c < cells; ++c) {
        mask.ptr<uint8_t>()[c] = confidence[c] < 1;
        if (confidence[c] >= 1)
          sources.push_back(c);
      }
      cv::distanceTransform(mask, distance, nearest, cv::DIST_L2, 5, cv::DIST_LABEL_PIXEL);
      double radius2 = std::pow(radius_m / resolution, 2);
      for (int c = 0; c < cells; ++c)
        if (confidence[c] < 1) {
          int label = nearest.ptr<int>()[c];
          if (label <= 0 || label > int(sources.size()))
            continue;
          int src = sources[label - 1], di = c / n - src / n, dj = c % n - src % n;
          if (di * di + dj * dj <= radius2) {
            height[c] = height[src];
            confidence[c] = .5f;
          }
        }
    }
    std::sort(all.begin(), all.end(), less);
    for (int b = 0; b < count;) {
      int e = b + 1;
      while (e < count && keys[all[e]] == keys[all[b]])
        ++e;
      int k = all[e - 1], c = keys[k];
      int8_t label = labels[k];
      raw[c] = label;
      bool bad = slope[c] > max_slope || rough[c] > max_roughness;
      if (label == 0 && confidence[c] >= 1 && std::isfinite(slope[c]) && !bad)
        state[c] = 0;
      if (label == 1 || (label == 0 && bad))
        state[c] = 1;
      b = e;
    }
    return 0;
  } catch (...) {
    return -3;
  }
}

extern "C" int ffs_ground_surface(const float* xyz, const int8_t* labels, const int32_t* keys,
                                  int count, int n, double resolution, double radius_m,
                                  double max_slope, double max_roughness, float* output,
                                  int8_t* state, int8_t* raw) noexcept {
  return ground_surface(xyz, labels, keys, count, n, resolution, radius_m, max_slope, max_roughness,
                        output, state, raw, false);
}
extern "C" int ffs_ground_surface_cuda(const float* xyz, const int8_t* labels, const int32_t* keys,
                                       int count, int n, double resolution, double radius_m,
                                       double max_slope, double max_roughness, float* output,
                                       int8_t* state, int8_t* raw) noexcept {
  return ground_surface(xyz, labels, keys, count, n, resolution, radius_m, max_slope, max_roughness,
                        output, state, raw, true);
}
