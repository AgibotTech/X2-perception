#pragma once
#include "ffstereo/utils/common.h"
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>

namespace ffstereo {

enum class Precision { FP32, FP16, INT8 };
struct BuildOptions {
  Precision precision = Precision::FP16;
  int32_t workspace_size = -1;
  std::string calibration_path;
  int32_t calibration_batch_sz = 1;
  int device_id = 0;
  std::string feature_engine_path;
  int32_t max_disp = 192;
  int32_t cv_group = 8;
  bool normalize_gwc = true;
};

class TRTLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, nvinfer1::AsciiChar const* msg) noexcept override {
    try {
      if (severity <= Severity::kERROR)
        spdlog::error("TRT: {}", msg);
      else if (severity == Severity::kWARNING)
        spdlog::warn("TRT: {}", msg);
      else if (severity == Severity::kINFO)
        spdlog::debug("TRT: {}", msg);
    } catch (...) {
    }
  }
};

struct TensorInfo {
  std::string name;
  nvinfer1::Dims shape;
  nvinfer1::DataType dtype;
  nvinfer1::TensorIOMode io_mode;
  size_t byte_size;
  nvinfer1::TensorLocation location;
};

// Fixed-shape, linear, FLOAT/HALF device tensors only. No Torch, dynamic shapes,
// host shape tensors, implicit casts, or positional I/O assumptions.
class TrtEngine {
 public:
  TrtEngine(const std::string& engine_path, int device_id = 0);
  ~TrtEngine() noexcept;
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  // Caller owns the allocation and keeps it alive through stream completion.
  // dtype and capacity must describe the actual allocation, not the expected IO.
  void set_input(const std::string& name, void* device_ptr, nvinfer1::Dims shape,
                 nvinfer1::DataType dtype, size_t capacity_bytes);
  void* get_output(const std::string& name) const;
  nvinfer1::Dims get_output_shape(const std::string& name) const;
  nvinfer1::DataType get_tensor_dtype(const std::string& name) const;
  const TensorInfo& tensor(const std::string& name) const;
  size_t output_capacity(const std::string& name) const;
  void execute(cudaStream_t stream);
  void enable_cuda_graph(bool enabled);

  const std::vector<TensorInfo>& inputs() const {
    return inputs_;
  }
  const std::vector<TensorInfo>& outputs() const {
    return outputs_;
  }
  static size_t dtype_size(nvinfer1::DataType dtype);
  static size_t volume(nvinfer1::Dims shape);
  static bool same_shape(nvinfer1::Dims a, nvinfer1::Dims b);

 private:
  void release() noexcept;
  TRTLogger logger_;  // Must outlive runtime, engine and context.
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<TensorInfo> inputs_, outputs_;
  std::unordered_map<std::string, void*> output_buffers_;
  std::unordered_set<std::string> bound_inputs_;
  int device_id_ = 0;
  cudaStream_t execution_stream_ = nullptr;
  bool executed_ = false;
  bool graph_enabled_ = false;
  cudaGraphExec_t graph_exec_ = nullptr;
};

// Available only when explicitly configured with FFSTEREO_ENABLE_BUILDER=ON.
bool onnx2engine(const std::string& onnx_path, const std::string& engine_path,
                 const BuildOptions& options = BuildOptions{});
}  // namespace ffstereo
