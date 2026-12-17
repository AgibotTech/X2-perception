#include "ffstereo/backends/tensorrt.h"
#include <NvInferPlugin.h>
#include <mutex>
#ifdef FFSTEREO_ENABLE_BUILDER
#include <NvOnnxParser.h>
#endif
#include <algorithm>
#include <fstream>
#include <cstdint>
#include <cuda.h>
extern "C" const char* ffstereo_backends_abi() {
  return FFSTEREO_RUNTIME_ABI;
}

namespace ffstereo {
namespace {
// Plugin registry retains this logger; do not hand it an engine-instance logger.
void register_plugins() {
  static TRTLogger plugin_logger;
  static std::once_flag once;
  std::call_once(once, [] {
    if (!initLibNvInferPlugins(&plugin_logger, ""))
      throw std::runtime_error("Failed to register installed TensorRT standard plugins");
  });
}
}  // namespace

size_t TrtEngine::dtype_size(nvinfer1::DataType dtype) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
      return sizeof(float);
    case nvinfer1::DataType::kHALF:
      return 2;
    default:
      throw std::invalid_argument("Only FLOAT/HALF TensorRT I/O is supported");
  }
}

size_t TrtEngine::volume(nvinfer1::Dims shape) {
  if (shape.nbDims <= 0 || shape.nbDims > nvinfer1::Dims::MAX_DIMS)
    throw std::invalid_argument("Invalid/scalar TensorRT shape");
  size_t result = 1;
  for (int i = 0; i < shape.nbDims; ++i) {
    if (shape.d[i] <= 0)
      throw std::invalid_argument("Dynamic/empty TensorRT shape is not supported");
    result = checked_product(result, static_cast<size_t>(shape.d[i]));
  }
  return result;
}

bool TrtEngine::same_shape(nvinfer1::Dims a, nvinfer1::Dims b) {
  if (a.nbDims != b.nbDims)
    return false;
  for (int i = 0; i < a.nbDims; ++i)
    if (a.d[i] != b.d[i])
      return false;
  return true;
}

TrtEngine::TrtEngine(const std::string& path, int device_id) : device_id_(device_id) {
  DeviceScope device(device_id_);
  try {
    register_plugins();
    const auto data = load_file(path);
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_)
      throw std::runtime_error("Failed to create TensorRT runtime");
    engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
    if (!engine_)
      throw std::runtime_error("Failed to deserialize TensorRT engine: " + path);
    context_.reset(engine_->createExecutionContext());
    if (!context_)
      throw std::runtime_error("Failed to create TensorRT execution context: " + path);
    const int count = engine_->getNbIOTensors();
    if (count <= 0)
      throw std::runtime_error("Engine has no I/O: " + path);
    std::unordered_set<std::string> names;
    for (int i = 0; i < count; ++i) {
      const char* name = engine_->getIOTensorName(i);
      if (!name || !*name || !names.insert(name).second)
        throw std::runtime_error("Invalid/duplicate TensorRT I/O name");
      TensorInfo info{name,
                      engine_->getTensorShape(name),
                      engine_->getTensorDataType(name),
                      engine_->getTensorIOMode(name),
                      0,
                      engine_->getTensorLocation(name)};
      if (info.location != nvinfer1::TensorLocation::kDEVICE || engine_->isShapeInferenceIO(name))
        throw std::runtime_error("Host/shape I/O is not supported: " + info.name);
      const int components = engine_->getTensorComponentsPerElement(name);
      const int component_bytes = engine_->getTensorBytesPerComponent(name);
      // TensorRT 10.7 documents -1 for these queries on non-vectorized I/O.
      if (engine_->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
          engine_->getTensorVectorizedDim(name) != -1 || (components != -1 && components != 1) ||
          (component_bytes != -1 && component_bytes != static_cast<int>(dtype_size(info.dtype))))
        throw std::runtime_error("Nonlinear/packed TensorRT I/O is not supported: " + info.name);
      info.byte_size = checked_product(volume(info.shape), dtype_size(info.dtype));
      if (!same_shape(info.shape, context_->getTensorShape(name)))
        throw std::runtime_error("Unresolved execution shape: " + info.name);
      const auto strides = context_->getTensorStrides(name);
      if (strides.nbDims != info.shape.nbDims)
        throw std::runtime_error("Invalid TensorRT stride rank: " + info.name);
      size_t expected_stride = 1;
      for (int axis = info.shape.nbDims - 1; axis >= 0; --axis) {
        if (strides.d[axis] <= 0 || static_cast<size_t>(strides.d[axis]) != expected_stride)
          throw std::runtime_error("Non-contiguous TensorRT I/O strides: " + info.name);
        expected_stride = checked_product(expected_stride, static_cast<size_t>(info.shape.d[axis]));
      }
      if (info.io_mode == nvinfer1::TensorIOMode::kINPUT)
        inputs_.push_back(info);
      else if (info.io_mode == nvinfer1::TensorIOMode::kOUTPUT)
        outputs_.push_back(info);
      else
        throw std::runtime_error("Invalid TensorRT I/O mode: " + info.name);
      spdlog::info("TRT I/O {}: dtype={} elements={} bytes={} device/linear", info.name,
                   static_cast<int>(info.dtype), volume(info.shape), info.byte_size);
    }
    // Allocate once, before any work is enqueued. No hot-path cudaMalloc/free.
    for (const auto& out : outputs_) {
      auto entry = output_buffers_.emplace(out.name, nullptr);
      CHECK_CUDA_RUNTIME(cudaMalloc(&entry.first->second, out.byte_size));
      if (!context_->setTensorAddress(out.name.c_str(), entry.first->second))
        throw std::runtime_error("Failed to bind TensorRT output: " + out.name);
    }
  } catch (...) {
    release();
    throw;
  }
}

void TrtEngine::release() noexcept {
  int previous = device_id_;
  const auto got_device = cudaGetDevice(&previous);
  cuda_cleanup(got_device, "query cleanup device");
  cuda_cleanup(cudaSetDevice(device_id_), "select engine cleanup device");
  if (executed_)
    cuda_cleanup(cudaStreamSynchronize(execution_stream_), "wait for engine cleanup");
  if (graph_exec_)
    cuda_cleanup(cudaGraphExecDestroy(graph_exec_), "destroy TensorRT graph");
  graph_exec_ = nullptr;
  context_.reset();
  for (auto& entry : output_buffers_) {
    if (entry.second)
      cuda_cleanup(cudaFree(entry.second), "free TensorRT output");
  }
  output_buffers_.clear();
  engine_.reset();
  runtime_.reset();
  if (got_device == cudaSuccess)
    cuda_cleanup(cudaSetDevice(previous), "restore engine cleanup device");
}
TrtEngine::~TrtEngine() noexcept {
  release();
}

const TensorInfo& TrtEngine::tensor(const std::string& name) const {
  for (const auto& t : inputs_)
    if (t.name == name)
      return t;
  for (const auto& t : outputs_)
    if (t.name == name)
      return t;
  throw std::invalid_argument("Unknown TensorRT I/O: " + name);
}

void TrtEngine::set_input(const std::string& name, void* ptr, nvinfer1::Dims shape,
                          nvinfer1::DataType dtype, size_t capacity_bytes) {
  DeviceScope device(device_id_);
  const auto& info = tensor(name);
  if (info.io_mode != nvinfer1::TensorIOMode::kINPUT)
    throw std::invalid_argument("Not a TensorRT input: " + name);
  if (!ptr || !same_shape(shape, info.shape) || dtype != info.dtype ||
      capacity_bytes < info.byte_size)
    throw std::invalid_argument("Input pointer/shape/dtype/capacity mismatch: " + name);
  if (reinterpret_cast<uintptr_t>(ptr) % 256 != 0)
    throw std::invalid_argument("TensorRT input must be 256-byte aligned: " + name);
  cudaPointerAttributes attributes{};
  CHECK_CUDA_RUNTIME(cudaPointerGetAttributes(&attributes, ptr));
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != device_id_)
    throw std::invalid_argument("Input must be CUDA device memory on the selected device: " + name);
  CUdeviceptr base = 0;
  size_t allocation_size = 0;
  const CUresult range_result =
      cuMemGetAddressRange(&base, &allocation_size, reinterpret_cast<CUdeviceptr>(ptr));
  if (range_result != CUDA_SUCCESS)
    throw std::runtime_error("Cannot query CUDA allocation capacity: " + name + " (driver error " +
                             std::to_string(range_result) + ")");
  const auto offset = reinterpret_cast<uintptr_t>(ptr) - static_cast<uintptr_t>(base);
  if (offset > allocation_size || capacity_bytes > allocation_size - offset)
    throw std::invalid_argument("Declared input capacity exceeds CUDA allocation: " + name);
  if (graph_exec_ && context_->getTensorAddress(name.c_str()) != ptr)
    throw std::invalid_argument("Captured TensorRT input allocation changed: " + name);
  // All dimensions are static and validated; setInputShape is dynamic-input-only
  // on TensorRT 10.7. Check the current shape and bind the pointer explicitly.
  if (!same_shape(context_->getTensorShape(name.c_str()), shape) ||
      !context_->setTensorAddress(name.c_str(), ptr))
    throw std::runtime_error("Failed to bind fixed TensorRT input: " + name);
  bound_inputs_.insert(name);
}

void* TrtEngine::get_output(const std::string& name) const {
  if (tensor(name).io_mode != nvinfer1::TensorIOMode::kOUTPUT)
    throw std::invalid_argument("Not a TensorRT output: " + name);
  return output_buffers_.at(name);
}
nvinfer1::Dims TrtEngine::get_output_shape(const std::string& name) const {
  if (tensor(name).io_mode != nvinfer1::TensorIOMode::kOUTPUT)
    throw std::invalid_argument("Not a TensorRT output: " + name);
  return tensor(name).shape;
}
nvinfer1::DataType TrtEngine::get_tensor_dtype(const std::string& name) const {
  return tensor(name).dtype;
}
size_t TrtEngine::output_capacity(const std::string& name) const {
  (void)get_output(name);
  return tensor(name).byte_size;
}

void TrtEngine::enable_cuda_graph(bool enabled) {
  if (executed_)
    throw std::logic_error("Configure CUDA graph before first execution");
  graph_enabled_ = enabled;
}

void TrtEngine::execute(cudaStream_t stream) {
  DeviceScope device(device_id_);
  if (executed_ && stream != execution_stream_)
    throw std::invalid_argument("An engine context must stay on one CUDA stream");
  if (bound_inputs_.size() != inputs_.size())
    throw std::runtime_error("All TensorRT inputs must be rebound before every execution");
  for (const auto& info : inputs_)
    if (!same_shape(context_->getTensorShape(info.name.c_str()), info.shape))
      throw std::runtime_error("Execution input shape changed: " + info.name);
  for (const auto& out : outputs_)
    if (!same_shape(context_->getTensorShape(out.name.c_str()), out.shape))
      throw std::runtime_error("Execution output shape changed: " + out.name);
  bound_inputs_.clear();
  // enqueueV3 can enqueue work before returning failure; cleanup must wait then too.
  const bool warmed = executed_;
  execution_stream_ = stream;
  executed_ = true;
  if (graph_exec_) {
    CHECK_CUDA_RUNTIME(cudaGraphLaunch(graph_exec_, stream));
  } else if (graph_enabled_ && warmed) {
    // First ordinary execution flushes TensorRT's deferred setup. All device
    // allocations are fixed, and set_input rejects changed pointers after capture.
    cudaGraph_t captured = nullptr;
    bool capturing = false;
    try {
      CHECK_CUDA_RUNTIME(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      capturing = true;
      if (!context_->enqueueV3(stream))
        throw std::runtime_error("TensorRT capture enqueueV3 failed");
      const auto status = cudaStreamEndCapture(stream, &captured);
      capturing = false;
      CHECK_CUDA_RUNTIME(status);
      CHECK_CUDA_RUNTIME(cudaGraphInstantiate(&graph_exec_, captured, 0));
      CHECK_CUDA_RUNTIME(cudaGraphDestroy(captured));
      captured = nullptr;
      CHECK_CUDA_RUNTIME(cudaGraphLaunch(graph_exec_, stream));
      spdlog::info("TensorRT post CUDA graph captured; fixed device buffers, new data every frame");
    } catch (...) {
      if (capturing) {
        cudaGraph_t discarded = nullptr;
        cuda_cleanup(cudaStreamEndCapture(stream, &discarded), "end failed graph capture");
        if (discarded)
          cuda_cleanup(cudaGraphDestroy(discarded), "destroy failed graph capture");
      }
      if (captured)
        cuda_cleanup(cudaGraphDestroy(captured), "destroy incomplete graph");
      throw;
    }
  } else {
    if (!context_->enqueueV3(stream))
      throw std::runtime_error("TensorRT enqueueV3 failed");
  }
}

#ifndef FFSTEREO_ENABLE_BUILDER
bool onnx2engine(const std::string&, const std::string&, const BuildOptions&) {
  throw std::runtime_error(
      "Engine builder is disabled; supply prebuilt same-weight TensorRT 10.7 plans");
}
#else
bool onnx2engine(const std::string& source, const std::string& destination,
                 const BuildOptions& options) {
  if (options.precision == Precision::INT8)
    throw std::invalid_argument(
        "Legacy INT8 calibration is outside the strict same-weight runtime contract");
  DeviceScope device(options.device_id);
  register_plugins();
  TRTLogger logger;
  auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
  if (!builder)
    throw std::runtime_error("Cannot create TensorRT builder");
  auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
  if (!network)
    throw std::runtime_error("Cannot create TensorRT network");
  auto parser =
      std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
  if (!parser || !parser->parseFromFile(source.c_str(),
                                        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
    throw std::runtime_error("ONNX parse failed: " + source);
  for (int i = 0; i < network->getNbInputs(); ++i) {
    const auto* input = network->getInput(i);
    (void)TrtEngine::volume(input->getDimensions());
    (void)TrtEngine::dtype_size(input->getType());
  }
  auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
  if (!config)
    throw std::runtime_error("Cannot create TensorRT builder config");
  if (options.workspace_size == 0 || options.workspace_size < -1)
    throw std::invalid_argument("Workspace must be -1 or a positive MiB count");
  if (options.workspace_size > 0)
    config->setMemoryPoolLimit(
        nvinfer1::MemoryPoolType::kWORKSPACE,
        checked_product(static_cast<size_t>(options.workspace_size), 1024 * 1024));
  if (options.precision == Precision::FP16)
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
  auto plan =
      std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
  if (!plan)
    throw std::runtime_error("TensorRT engine build failed");
  std::ofstream file(destination, std::ios::binary);
  if (!file || !file.write(static_cast<const char*>(plan->data()),
                           static_cast<std::streamsize>(plan->size())))
    throw std::runtime_error("Engine write failed: " + destination);
  file.close();
  if (!file)
    throw std::runtime_error("Engine close failed: " + destination);
  return true;
}
#endif
}  // namespace ffstereo
