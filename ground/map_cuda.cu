// CUDA map arithmetic. Host owns history/TF; this library owns one reusable stream.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <chrono>

namespace {
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
struct Buffer {
  void* data = nullptr;
  size_t capacity = 0;
  ~Buffer() {
    if (data)
      cudaFree(data);
  }
  void reserve(size_t size) {
    if (size <= capacity)
      return;
    if (data) {
      check(cudaFree(data));
      data = nullptr;
      capacity = 0;
    }
    check(cudaMalloc(&data, size));
    capacity = size;
  }
  template <class T>
  T* as() {
    return static_cast<T*>(data);
  }
};
struct HostBuffer {
  void* data = nullptr;
  size_t capacity = 0;
  ~HostBuffer() {
    if (data)
      cudaFreeHost(data);
  }
  void reserve(size_t size) {
    if (size <= capacity)
      return;
    if (data) {
      check(cudaFreeHost(data));
      data = nullptr;
      capacity = 0;
    }
    check(cudaHostAlloc(&data, size, cudaHostAllocMapped));
    capacity = size;
  }
};
struct Runtime {
  cudaStream_t stream{};
  Buffer layers, history, heights, keys, winners, snapshot, occupancy, geometry;
  HostBuffer host_layers, host_history, mapped_heights, mapped_keys, mapped_snapshot,
      mapped_occupancy;
  int shared_cells = 0;
  bool mapped =
      std::getenv("FFS_MAP_SHARED") && std::strcmp(std::getenv("FFS_MAP_SHARED"), "1") == 0;
  Runtime() {
    const char* priority = std::getenv("FFS_MAP_HIGH_PRIORITY");
    if (priority && std::strcmp(priority, "1") == 0) {
      int least = 0, greatest = 0;
      check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
      check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
    } else {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
  }
  ~Runtime() {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
  }
};
__global__ void ground_geometry(const float* height, int n, double resolution, float* result) {
  int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= n * n)
    return;
  double count = 0, sx = 0, sy = 0, sz = 0, xx = 0, yy = 0, xy = 0, xz = 0, yz = 0, zz = 0;
  int i = cell / n, j = cell % n;
  for (int di = -2; di <= 2; ++di)
    for (int dj = -2; dj <= 2; ++dj) {
      int a = i + di, b = j + dj;
      if (a < 0 || a >= n || b < 0 || b >= n)
        continue;
      float v = height[a * n + b];
      if (!isfinite(v))
        continue;
      double x = di * resolution, y = dj * resolution, z = v;
      count += 1;
      sx += x;
      sy += y;
      sz += z;
      xx += x * x;
      yy += y * y;
      xy += x * y;
      xz += x * z;
      yz += y * z;
      zz += z * z;
    }
  double safe = fmax(count, 1.0);
  xx -= sx * sx / safe;
  yy -= sy * sy / safe;
  xy -= sx * sy / safe;
  xz -= sx * sz / safe;
  yz -= sy * sz / safe;
  double det = xx * yy - xy * xy;
  float slope = NAN, rough = NAN;
  if (count >= 6 && det > 1e-8) {
    double ax = (xz * yy - yz * xy) / det, ay = (yz * xx - xz * xy) / det;
    slope = atan(hypot(ax, ay)) * 180.0 / 3.14159265358979323846;
    rough = sqrt(fmax((zz - sz * sz / safe - ax * xz - ay * yz) / safe, 0.0));
  }
  result[cell] = slope;
  result[n * n + cell] = rough;
}
__global__ void aggregate(const float* z, const int32_t* keys, int count, int cells,
                          unsigned long long* winners) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count || keys[k] < 0 || keys[k] >= cells || !isfinite(z[k]))
    return;
  unsigned bits = __float_as_uint(z[k]);
  // Canonicalize signed zero: NumPy's stable sort treats -0 and +0 as equal.
  if (z[k] == 0)
    bits = 0;
  unsigned ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
  atomicMax(winners + keys[k], (static_cast<unsigned long long>(ordered) << 32) | unsigned(k));
}
__global__ void fuse(float* layers, double* history, const float* z,
                     const unsigned long long* winners, int n, double resolution, double cx,
                     double cy, float obstacle_height, float max_step, float confidence,
                     float measurement_variance, double stamp, float* snapshot, int8_t* occupancy) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, cells = n * n;
  if (c >= cells)
    return;
  float elevation = layers[c], variance = layers[cells + c];
  float semantic = layers[2 * cells + c], free = layers[3 * cells + c];
  float reference = layers[4 * cells + c], support = layers[5 * cells + c];
  if (support <= 0)
    semantic = 0;
  if (support < 1)
    free = 0;
  auto winner = winners[c];
  if (winner) {
    float value = z[unsigned(winner)];
    if (isfinite(elevation)) {
      float gain = variance / (variance + measurement_variance);
      elevation = elevation + gain * (value - elevation);
      variance = (1 - gain) * variance;
    } else {
      elevation = value;
      variance = measurement_variance;
    }
    int state = int(layers[6 * cells + c]), raw = int(layers[7 * cells + c]);
    float residual = value - reference;
    // Negative sentinels select local terrain or the legacy scalar threshold.
    if (raw == -3) {
      state = value > reference ? 1 : 0;
    } else if (raw == -2) {
      float tolerance = layers[6 * cells + c];
      bool supported = isfinite(reference) && support > 0;
      bool bad = tolerance < 0;
      state = -1;
      if (supported && support >= 1 && !bad && fabsf(residual) <= tolerance)
        state = 0;
      if (supported && (residual > obstacle_height || residual < -max_step || bad))
        state = 1;
    } else {
      if (raw == 1 && isfinite(reference) && residual <= obstacle_height && residual >= -max_step)
        state = -1;
      if (state == 0 && isfinite(reference) && fabsf(residual) > 0.08f)
        state = -1;
    }
    if (state < 0)
      semantic = 0;
    if (state != 0)
      free = 0;
    if (state == 1)
      semantic = fminf(1.f, fmaxf(-1.f, semantic + confidence));
    if (state == 0) {
      semantic = fminf(1.f, fmaxf(-1.f, semantic - 0.5f * confidence));
      free = fminf(1.f, fmaxf(-1.f, free + confidence));
    }
    if (isfinite(stamp))
      history[c] = stamp;
    history[cells + c] = cx + ((n - 1) / 2.0 - c / n) * resolution;
    history[2 * cells + c] = cy + ((n - 1) / 2.0 - c % n) * resolution;
  }
  layers[c] = elevation;
  layers[cells + c] = variance;
  layers[2 * cells + c] = semantic;
  layers[3 * cells + c] = free;
  float semantic_label = semantic >= 1 ? 2.f : (free >= 1 ? 1.f : NAN);
  float free_label = free >= 1 ? 1.f : NAN;
  float values[4] = {elevation, semantic_label, free_label, isfinite(elevation) ? 0.f : NAN};
  int wire = (c % n) * n + c / n;
  for (int k = 0; k < 4; ++k) {
    snapshot[k * cells + c] = values[k];
    snapshot[(k + 4) * cells + wire] = values[k];
  }
  int occ = (n - 1 - c % n) * n + (n - 1 - c / n);
  occupancy[occ] = semantic >= 1 ? 100 : (free >= 1 ? 0 : -1);
}
}  // namespace
extern "C" {
void* ffs_cuda_map_create() noexcept {
  try {
    return new Runtime;
  } catch (...) {
    return nullptr;
  }
}
void ffs_cuda_map_destroy(void* handle) noexcept {
  delete static_cast<Runtime*>(handle);
}
void* ffs_cuda_map_state(void* handle, int n, int plane) noexcept {
  if (!handle || n < 1 || n > 512 || plane < 0 || plane > 6)
    return nullptr;
  auto& r = *static_cast<Runtime*>(handle);
  if (!r.mapped || (r.shared_cells && r.shared_cells != n * n))
    return nullptr;
  try {
    r.host_layers.reserve(8 * n * n * sizeof(float));
    r.host_history.reserve(3 * n * n * sizeof(double));
    r.shared_cells = n * n;
    return plane < 4 ? static_cast<void*>(static_cast<float*>(r.host_layers.data) + plane * n * n)
                     : static_cast<void*>(static_cast<double*>(r.host_history.data) +
                                          (plane - 4) * n * n);
  } catch (...) {
    return nullptr;
  }
}
int ffs_cuda_ground_geometry(const float* height, int n, double resolution, float* slope,
                             float* rough) noexcept {
  if (!height || !slope || !rough || n < 1 || n > 512 || !std::isfinite(resolution) ||
      resolution <= 0)
    return -1;
  try {
    thread_local Runtime runtime;
    int cells = n * n;
    runtime.geometry.reserve(3 * cells * sizeof(float));
    float* device = runtime.geometry.as<float>();
    check(cudaMemcpyAsync(device, height, cells * sizeof(float), cudaMemcpyHostToDevice,
                          runtime.stream));
    ground_geometry<<<(cells + 127) / 128, 128, 0, runtime.stream>>>(device, n, resolution,
                                                                     device + cells);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(slope, device + cells, cells * sizeof(float), cudaMemcpyDeviceToHost,
                          runtime.stream));
    check(cudaMemcpyAsync(rough, device + 2 * cells, cells * sizeof(float), cudaMemcpyDeviceToHost,
                          runtime.stream));
    check(cudaStreamSynchronize(runtime.stream));
    return 0;
  } catch (...) {
    return -2;
  }
}
int ffs_cuda_map_update(void* handle, float* const* layers, double* const* history,
                        const float* heights, const int32_t* keys, int count, int n,
                        double resolution, double cx, double cy, float obstacle_height,
                        float max_step, float confidence, float measurement_variance, double stamp,
                        float* snapshot, int8_t* occupancy) noexcept {
  if (!handle || !layers || !history || !snapshot || !occupancy || n < 1 || n > 512 || count < 0 ||
      count > 1000000 || (count && (!heights || !keys)) || !std::isfinite(resolution) ||
      resolution <= 0 || !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(confidence) ||
      confidence <= 0 || confidence > 1 || !std::isfinite(measurement_variance) ||
      measurement_variance <= 0)
    return -1;
  auto& r = *static_cast<Runtime*>(handle);
  try {
    int cells = n * n;
    for (int k = 0; k < 8; ++k)
      if (!layers[k])
        return -1;
    for (int k = 0; k < 3; ++k)
      if (!history[k])
        return -1;
    r.host_layers.reserve(8 * cells * sizeof(float));
    r.host_history.reserve(3 * cells * sizeof(double));
    auto* host_layers = static_cast<float*>(r.host_layers.data);
    auto* host_history = static_cast<double*>(r.host_history.data);
    for (int k = 0; k < 8; ++k)
      if (host_layers + k * cells != layers[k])
        std::memcpy(host_layers + k * cells, layers[k], cells * sizeof(float));
    for (int k = 0; k < 3; ++k)
      if (host_history + k * cells != history[k])
        std::memcpy(host_history + k * cells, history[k], cells * sizeof(double));
    if (r.mapped) {
      // Jetson's integrated GPU can address page-locked host allocations directly.
      // CPU history and CUDA fusion share physical storage; stream completion is
      // mandatory before CPU consumers access any GPU-written output.
      cudaDeviceProp properties{};
      int device = 0;
      check(cudaGetDevice(&device));
      check(cudaGetDeviceProperties(&properties, device));
      if (!properties.integrated || !properties.canMapHostMemory)
        throw std::runtime_error("Shared map storage requires an integrated GPU");
      r.mapped_heights.reserve((count + 1) * sizeof(float));
      r.mapped_keys.reserve((count + 1) * sizeof(int32_t));
      r.mapped_snapshot.reserve(8 * cells * sizeof(float));
      r.mapped_occupancy.reserve(cells);
      if (count) {
        std::memcpy(r.mapped_heights.data, heights, count * sizeof(float));
        std::memcpy(r.mapped_keys.data, keys, count * sizeof(int32_t));
      }
      auto device_pointer = [](void* host) {
        void* device = nullptr;
        check(cudaHostGetDevicePointer(&device, host, 0));
        return device;
      };
      auto* shared_layers = static_cast<float*>(device_pointer(host_layers));
      auto* shared_history = static_cast<double*>(device_pointer(host_history));
      auto* shared_heights = static_cast<float*>(device_pointer(r.mapped_heights.data));
      auto* shared_keys = static_cast<int32_t*>(device_pointer(r.mapped_keys.data));
      auto* shared_snapshot = static_cast<float*>(device_pointer(r.mapped_snapshot.data));
      auto* shared_occupancy = static_cast<int8_t*>(device_pointer(r.mapped_occupancy.data));
      r.winners.reserve(cells * sizeof(unsigned long long));
      check(cudaMemsetAsync(r.winners.data, 0, cells * sizeof(unsigned long long), r.stream));
      if (count) {
        aggregate<<<(count + 127) / 128, 128, 0, r.stream>>>(
            shared_heights, shared_keys, count, cells, r.winners.as<unsigned long long>());
        check(cudaGetLastError());
      }
      fuse<<<(cells + 127) / 128, 128, 0, r.stream>>>(
          shared_layers, shared_history, shared_heights, r.winners.as<unsigned long long>(), n,
          resolution, cx, cy, obstacle_height, max_step, confidence, measurement_variance, stamp,
          shared_snapshot, shared_occupancy);
      check(cudaGetLastError());
      check(cudaStreamSynchronize(r.stream));
      std::memcpy(snapshot, r.mapped_snapshot.data, 8 * cells * sizeof(float));
      std::memcpy(occupancy, r.mapped_occupancy.data, cells);
    } else {
      r.layers.reserve(8 * cells * sizeof(float));
      r.history.reserve(3 * cells * sizeof(double));
      r.heights.reserve((count + 1) * sizeof(float));
      r.keys.reserve((count + 1) * sizeof(int32_t));
      r.winners.reserve(cells * sizeof(unsigned long long));
      r.snapshot.reserve(8 * cells * sizeof(float));
      r.occupancy.reserve(cells);
      check(cudaMemcpyAsync(r.layers.data, host_layers, 8 * cells * sizeof(float),
                            cudaMemcpyHostToDevice, r.stream));
      check(cudaMemcpyAsync(r.history.data, host_history, 3 * cells * sizeof(double),
                            cudaMemcpyHostToDevice, r.stream));
      check(cudaMemsetAsync(r.winners.data, 0, cells * sizeof(unsigned long long), r.stream));
      if (count) {
        check(cudaMemcpyAsync(r.heights.data, heights, count * sizeof(float),
                              cudaMemcpyHostToDevice, r.stream));
        check(cudaMemcpyAsync(r.keys.data, keys, count * sizeof(int32_t), cudaMemcpyHostToDevice,
                              r.stream));
        aggregate<<<(count + 127) / 128, 128, 0, r.stream>>>(r.heights.as<float>(),
                                                             r.keys.as<int32_t>(), count, cells,
                                                             r.winners.as<unsigned long long>());
        check(cudaGetLastError());
      }
      fuse<<<(cells + 127) / 128, 128, 0, r.stream>>>(
          r.layers.as<float>(), r.history.as<double>(), r.heights.as<float>(),
          r.winners.as<unsigned long long>(), n, resolution, cx, cy, obstacle_height, max_step,
          confidence, measurement_variance, stamp, r.snapshot.as<float>(),
          r.occupancy.as<int8_t>());
      check(cudaGetLastError());
      check(cudaMemcpyAsync(host_layers, r.layers.data, 4 * cells * sizeof(float),
                            cudaMemcpyDeviceToHost, r.stream));
      check(cudaMemcpyAsync(host_history, r.history.data, 3 * cells * sizeof(double),
                            cudaMemcpyDeviceToHost, r.stream));
      check(cudaMemcpyAsync(snapshot, r.snapshot.data, 8 * cells * sizeof(float),
                            cudaMemcpyDeviceToHost, r.stream));
      check(cudaMemcpyAsync(occupancy, r.occupancy.data, cells, cudaMemcpyDeviceToHost, r.stream));
      check(cudaStreamSynchronize(r.stream));
    }
    for (int k = 0; k < 4; ++k)
      if (host_layers + k * cells != layers[k])
        std::memcpy(layers[k], host_layers + k * cells, cells * sizeof(float));
    for (int k = 0; k < 3; ++k)
      if (host_history + k * cells != history[k])
        std::memcpy(history[k], host_history + k * cells, cells * sizeof(double));
    return 0;
  } catch (...) {
    cudaStreamSynchronize(r.stream);
    return -2;
  }
}
}
