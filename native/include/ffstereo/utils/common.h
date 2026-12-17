#pragma once
#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>
#include <string>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <limits>

#define CHECK_CUDA_RUNTIME(call)                                                           \
  do {                                                                                     \
    const cudaError_t err = (call);                                                        \
    if (err != cudaSuccess)                                                                \
      throw std::runtime_error(std::string(#call) + " at " + __FILE__ + ":" +              \
                               std::to_string(__LINE__) + ": " + cudaGetErrorString(err)); \
  } while (0)

namespace ffstereo {

inline void cuda_cleanup(cudaError_t error, const char* operation) noexcept {
  if (error != cudaSuccess) {
    try {
      spdlog::error("{}: {}", operation, cudaGetErrorString(error));
    } catch (...) {
    }  // Destruction must not mask an inference/constructor exception.
  }
}

// Restore the caller's CUDA device, including on an exception.
class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    CHECK_CUDA_RUNTIME(cudaGetDevice(&previous_));
    if (previous_ != device)
      CHECK_CUDA_RUNTIME(cudaSetDevice(device));
  }
  ~DeviceScope() noexcept {
    cuda_cleanup(cudaSetDevice(previous_), "restore CUDA device");
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_ = 0;
};

inline size_t checked_product(size_t a, size_t b) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
    throw std::overflow_error("Tensor byte/element count overflow");
  return a * b;
}

inline bool file_exists(const std::string& path) {
  std::ifstream f(path);
  return f.good();
}

inline std::vector<unsigned char> load_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("Cannot open file: " + path);
  const auto end = f.tellg();
  if (end <= 0 || static_cast<uintmax_t>(end) >
                      static_cast<uintmax_t>(std::numeric_limits<std::streamsize>::max()))
    throw std::runtime_error("Empty or invalid engine file: " + path);
  std::vector<unsigned char> data(static_cast<size_t>(end));
  f.seekg(0, std::ios::beg);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())))
    throw std::runtime_error("Incomplete engine file read: " + path);
  return data;
}

}  // namespace ffstereo
