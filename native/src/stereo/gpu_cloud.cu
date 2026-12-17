#include <cmath>
#include <cstring>
#include <cub/device/device_select.cuh>
#include <limits>
#include <stdexcept>

#include "ffstereo/stereo/gpu_cloud.h"
#include "ffstereo/utils/common.h"

namespace ffstereo {
namespace {
constexpr int RW = 2048, RH = 1536, W = 640, H = 288, CW = 1024, CH = 768;
constexpr int N = W * H, MAX_POINTS = (W / 4) * (H / 4);
__device__ uint8_t sat(int v) { return static_cast<uint8_t>(max(0, min(255, v))); }
__global__ void nv12_bgr(const uint8_t* raw, uint8_t* bgr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= RW * RH) return;
  int x = i % RW, y = i / RW, u = raw[RW * RH + (y / 2) * RW + (x & ~1)] - 128,
      v = raw[RW * RH + (y / 2) * RW + (x & ~1) + 1] - 128;
  int yy = max(0, int(raw[i]) - 16) * 1220542;
  bgr[3 * i] = sat((yy + 2116026 * u + (1 << 19)) >> 20);
  bgr[3 * i + 1] = sat((yy - 409993 * u - 852492 * v + (1 << 19)) >> 20);
  bgr[3 * i + 2] = sat((yy + 1673527 * v + (1 << 19)) >> 20);
}
__global__ void remap_bgr(const uint8_t* bgr, const float* map, uint8_t* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= CW * CH) return;
  float mx = map[2 * i], my = map[2 * i + 1];
  // Maps originate from CV_16SC2/CV_16UC1 and are exact multiples of 1/32.
  int ix = __float2int_rd(mx), iy = __float2int_rd(my);
  int ax = __float2int_rn((mx - ix) * 32), ay = __float2int_rn((my - iy) * 32);
  for (int c = 0; c < 3; ++c) {
    int sum = 0;
    for (int dy = 0; dy < 2; ++dy)
      for (int dx = 0; dx < 2; ++dx) {
        int x = ix + dx, y = iy + dy;
        if (x >= 0 && x < RW && y >= 0 && y < RH)
          sum += int(bgr[3 * (y * RW + x) + c]) * (dx ? ax : 32 - ax) * (dy ? ay : 32 - ay);
      }
    out[3 * i + c] = sat((sum + 512) >> 10);
  }
}
__global__ void area_chw(const uint8_t* image, uint8_t* small, float* chw) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  int x = i % W, y = i / W + 192;
  // Exact rational coverage for 1024/640=768/480=8/5. Crop [0:640,192:480] on the 640x480 grid; no
  // rescale.
  for (int c = 0; c < 3; ++c) {
    float sum = 0;
    for (int sy = (y * 8) / 5; sy < ((y + 1) * 8 + 4) / 5; ++sy) {
      int wy = min((y + 1) * 8, (sy + 1) * 5) - max(y * 8, sy * 5);
      float row = 0;
      for (int sx = (x * 8) / 5; sx < ((x + 1) * 8 + 4) / 5; ++sx) {
        int wx = min((x + 1) * 8, (sx + 1) * 5) - max(x * 8, sx * 5);
        row += float(image[3 * (sy * CW + sx) + c]) * (float(wx) / 8.f);
      }
      sum += row * (float(wy) / 8.f);
    }
    uint8_t value = sat(__float2int_rn(sum));
    small[3 * i + c] = value;
    chw[(2 - c) * N + i] = float(value);
  }
}
__global__ void depth_filter(const float* d, const uint8_t* masks, float* z, int* counters,
                             GpuCloudConfig c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  if (!isfinite(d[i])) atomicAdd(counters + 2, 1);
  float disp = d[i], depth = __fdiv_rn(c.fb, disp), u = float(i % W) - disp;
  bool inside = isfinite(u) && u >= 0 && u < W - 1;
  int ix = inside ? __float2int_rd(u) : 0, y = i / W;
  bool valid = isfinite(disp) && disp > .5f && depth >= c.near_m && depth <= c.far_m && masks[i] &&
               inside && masks[N + y * W + ix] && masks[N + y * W + min(ix + 1, W - 1)];
  z[i] = valid ? depth : __int_as_float(0x7fffffff);
}
__device__ bool edge_removed(const float* z, int x, int y, GpuCloudConfig c) {
  float center = z[y * W + x];
  if (!c.edge_enabled || !isfinite(center)) return false;
  // Organized radius-outlier filtering on the same stride-4 cloud grid.
  // Require three other nearby 3D samples; no full-cloud CPU round trip.
  if (c.isolated_only) {
    int support = 0;
    const double px = (double(x) - c.cx) * center / c.fx;
    const double py = (double(y) - c.cy) * center / c.fy;
    const double radius = .04 + .025 * center;
    for (int dy = -8; dy <= 8; dy += 4)
      for (int dx = -8; dx <= 8; dx += 4) {
        int xx = x + dx, yy = y + dy;
        if ((!dx && !dy) || xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
        float v = z[yy * W + xx];
        if (!isfinite(v)) continue;
        double vx = (double(xx) - c.cx) * v / c.fx - px;
        double vy = (double(yy) - c.cy) * v / c.fy - py;
        double vz = double(v) - center;
        if (vx * vx + vy * vy + vz * vz <= radius * radius) ++support;
      }
    if (support < 3) return true;
  }
  float hi = 0, lo = 1e6f;
  for (int dy = -c.edge_k / 2; dy <= c.edge_k / 2; ++dy)
    for (int dx = -c.edge_k / 2; dx <= c.edge_k / 2; ++dx) {
      int xx = x + dx, yy = y + dy;
      if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
      float v = z[yy * W + xx];
      if (isfinite(v)) {
        hi = fmaxf(hi, v);
        lo = fminf(lo, v);
      }
    }
  if (!(hi - lo > c.edge_tau * center)) return false;
  if (!c.isolated_only) return true;
  int cnt = 0;
  for (int dy = -4; dy <= 4; dy += 4)
    for (int dx = -4; dx <= 4; dx += 4) {
      int xx = x + dx, yy = y + dy;
      if ((dx == 0 && dy == 0) || xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
      float v = z[yy * W + xx];
      if (isfinite(v) && fabsf(v - center) <= .05f * center + .03f) ++cnt;
    }
  return cnt <= 1;
}
__global__ void cloud(const float* z, const uint8_t* bgr, float4* candidates, uint8_t* flags,
                      int* counters, GpuCloudConfig c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MAX_POINTS) return;
  int x = (i % (W / 4)) * 4, y = (i / (W / 4)) * 4;
  float depth = z[y * W + x];
  bool removed = edge_removed(z, x, y, c);
  if (removed) atomicAdd(counters + 1, 1);
  bool valid = isfinite(depth) && depth > 0 && !removed;
  flags[i] = valid;
  uint32_t rgb = (uint32_t(bgr[3 * (y * W + x) + 2]) << 16) |
                 (uint32_t(bgr[3 * (y * W + x) + 1]) << 8) | bgr[3 * (y * W + x)];
  candidates[i] =
      make_float4(float((double(x) - c.cx) * double(depth) / c.fx),
                  float((double(y) - c.cy) * double(depth) / c.fy), depth, __uint_as_float(rgb));
}
__global__ void final_depth(const float* src, float* dst, GpuCloudConfig c,
                            bool all_pixels = false) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  bool test = all_pixels || !c.isolated_only || (i % W % 4 == 0 && i / W % 4 == 0);
  dst[i] = (test && edge_removed(src, i % W, i / W, c)) ? __int_as_float(0x7fffffff) : src[i];
}
}  // namespace
void* GpuCloud::alloc(size_t n) {
  void* p = nullptr;
  CHECK_CUDA_RUNTIME(cudaMalloc(&p, n));
  allocations_.push_back(p);
  return p;
}
GpuCloud::GpuCloud(const float* maps, const uint8_t* masks, const GpuCloudConfig& c,
                   cudaStream_t stream)
    : config_(c) {
  if (!(std::isfinite(c.fx) && std::isfinite(c.fy) && std::isfinite(c.cx) && std::isfinite(c.cy) &&
        std::isfinite(c.fb) && c.fx > 0 && c.fy > 0 && c.fb > 0 && std::isfinite(c.near_m) &&
        std::isfinite(c.far_m) && c.near_m > 0 && c.far_m > c.near_m && c.stride == 4 &&
        (c.edge_k == 3 || c.edge_k == 5) && c.edge_tau > 0 && c.edge_tau <= .5f))
    throw std::invalid_argument("Invalid GPU cloud geometry/options (stride 4 required)");
  for (int i = 0; i < 2 * CW * CH * 2; ++i)
    if (!std::isfinite(maps[i]) || fabs(maps[i]) > 32768)
      throw std::invalid_argument("Invalid GPU rectification map");
  try {
    maps_ = static_cast<float*>(alloc(2 * CW * CH * 2 * sizeof(float)));
    masks_ = static_cast<uint8_t*>(alloc(2 * N));
    raw_ = static_cast<uint8_t*>(alloc(RW * RH * 3 / 2));
    bgr_ = static_cast<uint8_t*>(alloc(RW * RH * 3));
    rect_ = static_cast<uint8_t*>(alloc(CW * CH * 3));
    small_ = static_cast<uint8_t*>(alloc(2 * N * 3));
    depth_ = static_cast<float*>(alloc(N * sizeof(float)));
    validation_disp_ = static_cast<float*>(alloc(N * sizeof(float)));
    candidates_ = alloc(MAX_POINTS * sizeof(float4));
    compact_ = alloc(MAX_POINTS * sizeof(float4));
    flags_ = static_cast<uint8_t*>(alloc(MAX_POINTS));
    counters_ = static_cast<int*>(alloc(3 * sizeof(int)));
    CHECK_CUDA_RUNTIME(cub::DeviceSelect::Flagged(
        nullptr, select_bytes_, static_cast<float4*>(candidates_), flags_,
        static_cast<float4*>(compact_), counters_, MAX_POINTS, stream));
    select_temp_ = alloc(select_bytes_);
    CHECK_CUDA_RUNTIME(
        cudaMallocHost(reinterpret_cast<void**>(&host_points_), MAX_POINTS * sizeof(float4)));
    CHECK_CUDA_RUNTIME(cudaMallocHost(reinterpret_cast<void**>(&host_counters_), 3 * sizeof(int)));
    CHECK_CUDA_RUNTIME(
        cudaMallocHost(reinterpret_cast<void**>(&host_fusion_depth_), N * sizeof(float)));
    CHECK_CUDA_RUNTIME(cudaMallocHost(reinterpret_cast<void**>(&host_fusion_bgr_), N * 3));
    CHECK_CUDA_RUNTIME(cudaMemcpyAsync(maps_, maps, 2 * CW * CH * 2 * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_RUNTIME(cudaMemcpyAsync(masks_, masks, 2 * N, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream));
  } catch (...) {
    cudaStreamSynchronize(stream);
    release();
    throw;
  }
}
void GpuCloud::release() noexcept {
  for (void* p : allocations_) cudaFree(p);
  allocations_.clear();
  if (host_points_) cudaFreeHost(host_points_);
  if (host_counters_) cudaFreeHost(host_counters_);
  if (host_fusion_depth_) cudaFreeHost(host_fusion_depth_);
  if (host_fusion_bgr_) cudaFreeHost(host_fusion_bgr_);
  host_points_ = nullptr;
  host_counters_ = nullptr;
  host_fusion_depth_ = nullptr;
  host_fusion_bgr_ = nullptr;
}
GpuCloud::~GpuCloud() noexcept { release(); }
void GpuCloud::prepare_eye(const uint8_t* bytes, size_t size, const std::array<int, 4>& l, int eye,
                           float* chw, cudaStream_t stream, bool device_input) {
  // Layout: Y offset/pitch, UV offset/pitch. Reject truncated or overlapping camera planes.
  if (l[0] < 0 || l[2] < 0 || l[1] < RW || l[3] < RW || l[1] > 65536 || l[3] > 65536 ||
      size_t(l[0]) + size_t(l[1]) * (RH - 1) + RW > size ||
      size_t(l[2]) + size_t(l[3]) * (RH / 2 - 1) + RW > size ||
      size_t(l[2]) < size_t(l[0]) + size_t(l[1]) * RH)
    throw std::invalid_argument("Invalid/truncated NV12 layout");
  const uint8_t* raw = raw_;
  if (device_input) {
    if (l != std::array<int, 4>{0, RW, RW * RH, RW})
      throw std::invalid_argument("Device NV12 must be an owning packed snapshot");
    raw = bytes;
  } else {
    CHECK_CUDA_RUNTIME(
        cudaMemcpy2DAsync(raw_, RW, bytes + l[0], l[1], RW, RH, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_RUNTIME(cudaMemcpy2DAsync(raw_ + RW * RH, RW, bytes + l[2], l[3], RW, RH / 2,
                                         cudaMemcpyHostToDevice, stream));
  }
  nv12_bgr<<<(RW * RH + 255) / 256, 256, 0, stream>>>(raw, bgr_);
  remap_bgr<<<(CW * CH + 255) / 256, 256, 0, stream>>>(bgr_, maps_ + eye * CW * CH * 2, rect_);
  area_chw<<<(N + 255) / 256, 256, 0, stream>>>(rect_, small_ + eye * N * 3, chw);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
}
void GpuCloud::prepare(const uint8_t* l, size_t ls, const std::array<int, 4>& ll, const uint8_t* r,
                       size_t rs, const std::array<int, 4>& rl, float* lf, float* rf,
                       cudaStream_t stream, bool device_inputs) {
  prepare_eye(l, ls, ll, 0, lf, stream, device_inputs);
  prepare_eye(r, rs, rl, 1, rf, stream, device_inputs);
}
cv::Mat GpuCloud::download_prepared_bgr(cudaStream_t stream) {
  if (!fusion_outputs_enabled_) throw std::runtime_error("Early image requires fusion outputs");
  CHECK_CUDA_RUNTIME(
      cudaMemcpyAsync(host_fusion_bgr_, small_, N * 3, cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream));
  return fusion_bgr();  // owning copy survives the following inference and next frame
}
void GpuCloud::finish(const float* disp, cudaStream_t stream, bool require_finite) {
  require_finite_ = require_finite;
  CHECK_CUDA_RUNTIME(cudaMemsetAsync(counters_, 0, 3 * sizeof(int), stream));
  depth_filter<<<(N + 255) / 256, 256, 0, stream>>>(disp, masks_, depth_, counters_, config_);
  cloud<<<(MAX_POINTS + 255) / 256, 256, 0, stream>>>(
      depth_, small_, static_cast<float4*>(candidates_), flags_, counters_, config_);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
  CHECK_CUDA_RUNTIME(cub::DeviceSelect::Flagged(
      select_temp_, select_bytes_, static_cast<float4*>(candidates_), flags_,
      static_cast<float4*>(compact_), counters_, MAX_POINTS, stream));
  // Cloud-only mode downloads point records and counters; fusion inputs are opt-in.
  CHECK_CUDA_RUNTIME(cudaMemcpyAsync(host_points_, compact_, MAX_POINTS * sizeof(float4),
                                     cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA_RUNTIME(
      cudaMemcpyAsync(host_counters_, counters_, 3 * sizeof(int), cudaMemcpyDeviceToHost, stream));
  if (fusion_outputs_enabled_) {
    // Optional semantic fusion inputs, transferred only when that downstream chain is enabled.
    final_depth<<<(N + 255) / 256, 256, 0, stream>>>(depth_, validation_disp_, config_, true);
    CHECK_CUDA_RUNTIME(cudaGetLastError());
    CHECK_CUDA_RUNTIME(cudaMemcpyAsync(host_fusion_depth_, validation_disp_, N * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_RUNTIME(
        cudaMemcpyAsync(host_fusion_bgr_, small_, N * 3, cudaMemcpyDeviceToHost, stream));
  }
}
cv::Mat GpuCloud::points() const {
  if (require_finite_ && host_counters_[2])
    throw std::runtime_error("Native output contains nonfinite disparities");
  int n = host_counters_[0];
  if (n < 0 || n > MAX_POINTS) throw std::runtime_error("Invalid GPU point count");
  cv::Mat out(n, 4, CV_32F);
  if (n) std::memcpy(out.data, host_points_, n * sizeof(float4));
  return out;
}
void GpuCloud::enable_fusion_outputs() { fusion_outputs_enabled_ = true; }
cv::Mat GpuCloud::fusion_depth() const {
  if (!fusion_outputs_enabled_) throw std::runtime_error("GPU fusion outputs are disabled");
  cv::Mat out(H, W, CV_32F);
  std::memcpy(out.data, host_fusion_depth_, N * sizeof(float));
  return out;
}
cv::Mat GpuCloud::fusion_bgr() const {
  if (!fusion_outputs_enabled_) throw std::runtime_error("GPU fusion outputs are disabled");
  cv::Mat out(H, W, CV_8UC3);
  std::memcpy(out.data, host_fusion_bgr_, N * 3);
  return out;
}
int GpuCloud::removed() const { return host_counters_[1]; }
cv::Mat GpuCloud::validate_post(const float* disp, const uint8_t* bgr, cudaStream_t stream) {
  CHECK_CUDA_RUNTIME(
      cudaMemcpyAsync(validation_disp_, disp, N * sizeof(float), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA_RUNTIME(cudaMemcpyAsync(small_, bgr, N * 3, cudaMemcpyHostToDevice, stream));
  finish(validation_disp_, stream, false);
  // Independent dense-depth output makes validity and boundary comparisons possible offline.
  final_depth<<<(N + 255) / 256, 256, 0, stream>>>(depth_, validation_disp_, config_);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
  cv::Mat out(H, W, CV_32F);
  CHECK_CUDA_RUNTIME(cudaMemcpyAsync(out.data, validation_disp_, N * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream));
  return out;
}
cv::Mat GpuCloud::validate_pre(const uint8_t* bytes, size_t size, const std::array<int, 4>& layout,
                               cudaStream_t stream, int eye) {
  // Configuration/setup-only validation scratch. The hot path uses runner-owned float inputs.
  if (eye != 0 && eye != 1) throw std::invalid_argument("Eye must be 0 or 1");
  float* scratch = nullptr;
  CHECK_CUDA_RUNTIME(cudaMalloc(reinterpret_cast<void**>(&scratch), N * 3 * sizeof(float)));
  try {
    prepare_eye(bytes, size, layout, eye, scratch, stream);
    cv::Mat out(3, H * W, CV_32F);
    CHECK_CUDA_RUNTIME(
        cudaMemcpyAsync(out.data, scratch, N * 3 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream));
    cudaFree(scratch);
    return out;
  } catch (...) {
    cudaStreamSynchronize(stream);
    cudaFree(scratch);
    throw;
  }
}
}  // namespace ffstereo
