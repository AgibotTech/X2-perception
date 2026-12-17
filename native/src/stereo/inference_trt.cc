#include "ffstereo/stereo/inference_trt.h"
#include "ffstereo/stereo/gwc_volume.h"
#include <cstring>
#include <chrono>
#include <initializer_list>
#include <unordered_set>
extern "C" const char* ffstereo_trt_abi() {
  return FFSTEREO_RUNTIME_ABI;
}

namespace ffstereo {
namespace {
using DType = nvinfer1::DataType;
nvinfer1::Dims dims(std::initializer_list<int> values) {
  nvinfer1::Dims result{};
  result.nbDims = static_cast<int>(values.size());
  int i = 0;
  for (int value : values)
    result.d[i++] = value;
  return result;
}
const std::array<const char*, 6> feature_names{{"features_left_04", "features_left_08",
                                                "features_left_16", "features_left_32",
                                                "features_right_04", "stem_2x"}};
const std::array<int, 6> scales{{4, 8, 16, 32, 4, 2}};
void require_names(const std::vector<TensorInfo>& tensors,
                   std::unordered_set<std::string> expected) {
  if (tensors.size() != expected.size())
    throw std::invalid_argument("Unexpected TensorRT I/O count");
  for (const auto& tensor : tensors)
    if (!expected.erase(tensor.name))
      throw std::invalid_argument("Unexpected TensorRT I/O: " + tensor.name);
}
void require_shape(const TensorInfo& tensor, nvinfer1::Dims shape) {
  if (!TrtEngine::same_shape(tensor.shape, shape))
    throw std::invalid_argument("Stereo TensorRT shape mismatch: " + tensor.name);
}
void validate_image(const cv::Mat& image, int height, int width) {
  if (image.empty() || image.dims != 2 || image.rows != height || image.cols != width ||
      image.type() != CV_8UC3 || !image.isContinuous())
    throw std::invalid_argument("Expected C-contiguous CPU BGR uint8 image [" +
                                std::to_string(height) + "," + std::to_string(width) +
                                ",3]; no implicit resize/cast");
}
}  // namespace

StereoTRT::StereoTRT(const std::string& feature_path, const std::string& post_path,
                     const StereoConfig& config, int device_id)
    : config_(config), device_id_(device_id) {
  if (config_.model != "ffs" && config_.model != "las")
    throw std::invalid_argument("Unknown stereo model: " + config_.model);
  // Exact image-size/max_disp identity is enforced by the engine contract and the
  // build-time ABI string; here only sanity/divisibility and the GWC path flag.
  if (config_.height <= 0 || config_.width <= 0 || config_.max_disp <= 0 || config_.cv_group <= 0 ||
      config_.height % 4 || config_.width % 4 || config_.max_disp % 4 || !config_.normalize_gwc)
    throw std::invalid_argument(
        "Runtime requires 4-divisible height/width/max_disp, cv_group>0, normalize_gwc=true");
  DeviceScope device(device_id_);
  try {
    CHECK_CUDA_RUNTIME(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    feature_engine_ = std::make_unique<TrtEngine>(feature_path, device_id_);
    if (is_las()) {
      feature_engine_->enable_cuda_graph(config_.enable_post_cuda_graph);
    } else {
      post_engine_ = std::make_unique<TrtEngine>(post_path, device_id_);
      post_engine_->enable_cuda_graph(config_.enable_post_cuda_graph);
    }
    validate_contract();
    allocate_buffers();
    if (config_.enable_timing)
      for (auto& event : events_)
        CHECK_CUDA_RUNTIME(cudaEventCreate(&event));
  } catch (...) {
    release();
    throw;
  }
}

void StereoTRT::validate_contract() {
  if (is_las()) {
    require_names(feature_engine_->inputs(), {"left", "right"});
    require_names(feature_engine_->outputs(), {"disparity"});
    for (const char* name : {"left", "right"}) {
      const auto& input = feature_engine_->tensor(name);
      require_shape(input, dims({1, 3, config_.height, config_.width}));
      if (input.dtype != DType::kFLOAT)
        throw std::invalid_argument("LAS2-H requires RGB FLOAT 0..255 input");
    }
    const auto& output = feature_engine_->tensor("disparity");
    if (TrtEngine::volume(output.shape) != static_cast<size_t>(config_.height) * config_.width)
      throw std::invalid_argument("LAS2-H disparity shape mismatch");
    return;
  }
  require_names(feature_engine_->inputs(), {"left", "right"});
  std::unordered_set<std::string> feature_set(feature_names.begin(), feature_names.end());
  require_names(feature_engine_->outputs(), feature_set);
  feature_set.insert("gwc_volume");
  require_names(post_engine_->inputs(), feature_set);
  require_names(post_engine_->outputs(), {"disp"});
  require_shape(feature_engine_->tensor("left"), dims({1, 3, config_.height, config_.width}));
  require_shape(feature_engine_->tensor("right"), dims({1, 3, config_.height, config_.width}));
  for (const char* name : {"left", "right"})
    if (feature_engine_->tensor(name).dtype != DType::kFLOAT)
      throw std::invalid_argument("Feature model must accept RGB CHW FLOAT [0,255]");
  for (size_t i = 0; i < feature_names.size(); ++i) {
    const auto& feature = feature_engine_->tensor(feature_names[i]);
    if (feature.shape.nbDims != 4 || feature.shape.d[1] <= 0)
      throw std::invalid_argument("Expected NCHW feature: " + feature.name);
    require_shape(feature, dims({1, static_cast<int>(feature.shape.d[1]),
                                 config_.height / scales[i], config_.width / scales[i]}));
    require_shape(post_engine_->tensor(feature.name), feature.shape);
  }
  const auto& left = feature_engine_->tensor("features_left_04");
  require_shape(feature_engine_->tensor("features_right_04"), left.shape);
  if (left.shape.d[1] % 8 != 0)
    throw std::invalid_argument("GWC channels must be divisible by 8");
  require_shape(feature_engine_->tensor("stem_2x"),
                dims({1, 16, config_.height / 2, config_.width / 2}));
  require_shape(post_engine_->tensor("gwc_volume"),
                dims({1, 8, config_.max_disp / 4, config_.height / 4, config_.width / 4}));
  require_shape(post_engine_->tensor("disp"), dims({1, 1, config_.height, config_.width}));
  // Weight identity and valid_iters=8 are the export manifest's responsibility:
  // serialized TensorRT plans do not expose checkpoint provenance/GRU iteration count.
}

void StereoTRT::allocate(const std::string& name, size_t bytes) {
  if (bytes == 0)
    throw std::invalid_argument("Empty CUDA allocation: " + name);
  auto inserted = buffers_.emplace(name, nullptr);
  if (!inserted.second)
    throw std::logic_error("Duplicate CUDA buffer: " + name);
  CHECK_CUDA_RUNTIME(cudaMalloc(&inserted.first->second, bytes));
  capacities_.emplace(name, bytes);
}
void StereoTRT::allocate_buffers() {
  if (is_las()) {
    const size_t pixels = static_cast<size_t>(config_.height) * config_.width;
    allocate("image_staging", 3 * pixels);
    allocate("left_float", 3 * pixels * sizeof(float));
    allocate("right_float", 3 * pixels * sizeof(float));
    if (feature_engine_->tensor("disparity").dtype == DType::kHALF)
      allocate("disparity_float", pixels * sizeof(float));
    CHECK_CUDA_RUNTIME(cudaMallocHost(reinterpret_cast<void**>(&image_host_), 6 * pixels));
    CHECK_CUDA_RUNTIME(
        cudaMallocHost(reinterpret_cast<void**>(&disparity_host_), pixels * sizeof(float)));
    return;
  }
  const size_t pixels = static_cast<size_t>(config_.height) * config_.width;
  const size_t image_bytes = 3 * pixels;
  allocate("image_staging", image_bytes);
  for (const char* name : {"left", "right"}) {
    allocate(std::string(name) + "_float", image_bytes * sizeof(float));
    if (feature_engine_->tensor(name).dtype == DType::kHALF)
      allocate(std::string(name) + "_input", image_bytes * sizeof(__half));
  }
  for (const char* name : feature_names) {
    const auto& feature = feature_engine_->tensor(name);
    const auto& post = post_engine_->tensor(name);
    if (feature.dtype != post.dtype)
      allocate(std::string("post_") + name, post.byte_size);
  }
  for (const char* name : {"features_left_04", "features_right_04"}) {
    const auto& feature = feature_engine_->tensor(name);
    if (feature.dtype == DType::kFLOAT)
      allocate(std::string("gwc_") + name, TrtEngine::volume(feature.shape) * sizeof(__half));
    allocate(std::string("gwc_normalized_") + name,
             TrtEngine::volume(feature.shape) * sizeof(float));
  }
  const auto& gwc = post_engine_->tensor("gwc_volume");
  allocate("gwc_float", TrtEngine::volume(gwc.shape) * sizeof(float));
  if (gwc.dtype == DType::kHALF)
    allocate("gwc_input", gwc.byte_size);
  const auto& disparity = post_engine_->tensor("disp");
  if (disparity.dtype == DType::kHALF)
    allocate("disparity_float", pixels * sizeof(float));
  CHECK_CUDA_RUNTIME(cudaMallocHost(reinterpret_cast<void**>(&image_host_), 2 * image_bytes));
  CHECK_CUDA_RUNTIME(
      cudaMallocHost(reinterpret_cast<void**>(&disparity_host_), pixels * sizeof(float)));
}

void StereoTRT::release() noexcept {
  int previous = device_id_;
  const auto got_device = cudaGetDevice(&previous);
  cuda_cleanup(got_device, "query stereo cleanup device");
  cuda_cleanup(cudaSetDevice(device_id_), "select stereo cleanup device");
  if (stream_)
    cuda_cleanup(cudaStreamSynchronize(stream_), "wait for stereo cleanup");
  threshold_map_.reset();
  gpu_cloud_.reset();
  // Engine destructors also drain their stream. Destroy before destroying it.
  post_engine_.reset();
  feature_engine_.reset();
  for (auto& buffer : buffers_)
    if (buffer.second)
      cuda_cleanup(cudaFree(buffer.second), "free stereo device buffer");
  buffers_.clear();
  if (image_host_)
    cuda_cleanup(cudaFreeHost(image_host_), "free pinned image buffer");
  if (disparity_host_)
    cuda_cleanup(cudaFreeHost(disparity_host_), "free pinned disparity buffer");
  image_host_ = nullptr;
  disparity_host_ = nullptr;
  for (auto& event : events_) {
    if (event)
      cuda_cleanup(cudaEventDestroy(event), "destroy timing event");
    event = nullptr;
  }
  if (stream_)
    cuda_cleanup(cudaStreamDestroy(stream_), "destroy stereo stream");
  stream_ = nullptr;
  if (got_device == cudaSuccess)
    cuda_cleanup(cudaSetDevice(previous), "restore stereo cleanup device");
}
StereoTRT::~StereoTRT() noexcept {
  release();
}

void* StereoTRT::convert(const std::string& buffer, const void* source, DType source_dtype,
                         DType target_dtype, size_t count) {
  if (source_dtype == target_dtype)
    return const_cast<void*>(source);
  void* destination = buffers_.at(buffer);
  if (capacities_.at(buffer) < checked_product(count, TrtEngine::dtype_size(target_dtype)))
    throw std::logic_error("Conversion buffer capacity mismatch: " + buffer);
  if (source_dtype == DType::kFLOAT && target_dtype == DType::kHALF)
    cuda::launch_float_to_half(static_cast<const float*>(source), static_cast<__half*>(destination),
                               count, stream_);
  else if (source_dtype == DType::kHALF && target_dtype == DType::kFLOAT)
    cuda::launch_half_to_float(static_cast<const __half*>(source), static_cast<float*>(destination),
                               count, stream_);
  else
    throw std::invalid_argument("Unsupported conversion: " + buffer);
  return destination;
}

void StereoTRT::preprocess(const cv::Mat& image, const std::string& name, uint8_t* host) {
  const size_t bytes = 3 * static_cast<size_t>(config_.height) * config_.width;
  std::memcpy(host, image.data, bytes);
  auto staging = static_cast<uint8_t*>(buffers_.at("image_staging"));
  CHECK_CUDA_RUNTIME(cudaMemcpyAsync(staging, host, bytes, cudaMemcpyHostToDevice, stream_));
  auto float_image = static_cast<float*>(buffers_.at(name + "_float"));
  cuda::launch_bgr2rgb_nchw(staging, float_image, config_.height, config_.width, stream_);
  const auto& input = feature_engine_->tensor(name);
  void* ptr = convert(name + "_input", float_image, DType::kFLOAT, input.dtype, bytes);
  const size_t capacity =
      capacities_.at(name + (input.dtype == DType::kHALF ? "_input" : "_float"));
  feature_engine_->set_input(name, ptr, input.shape, input.dtype, capacity);
}

void StereoTRT::snapshot(StageTensors& snapshots, const std::string& name, const void* source,
                         nvinfer1::Dims shape, DType dtype) {
  std::array<int, nvinfer1::Dims::MAX_DIMS> sizes{};
  for (int i = 0; i < shape.nbDims; ++i)
    sizes[i] = static_cast<int>(shape.d[i]);
  cv::Mat host(shape.nbDims, sizes.data(), CV_32F);
  const size_t count = TrtEngine::volume(shape);
  if (dtype == DType::kFLOAT) {
    try {
      CHECK_CUDA_RUNTIME(cudaMemcpyAsync(host.data, source, count * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream_));
      CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream_));
    } catch (...) {
      cuda_cleanup(cudaStreamSynchronize(stream_),
                   "drain failed float snapshot before host release");
      throw;
    }
  } else if (dtype == DType::kHALF) {
    std::vector<__half> half(count);
    try {
      CHECK_CUDA_RUNTIME(cudaMemcpyAsync(half.data(), source, count * sizeof(__half),
                                         cudaMemcpyDeviceToHost, stream_));
      CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream_));
    } catch (...) {
      cuda_cleanup(cudaStreamSynchronize(stream_),
                   "drain failed half snapshot before host release");
      throw;
    }
    auto* data = reinterpret_cast<float*>(host.data);
    for (size_t i = 0; i < count; ++i)
      data[i] = __half2float(half[i]);
  } else
    throw std::invalid_argument("Unsupported snapshot dtype");
  snapshots.emplace(name, std::move(host));
}

void StereoTRT::infer(const cv::Mat& left, const cv::Mat& right, cv::Mat& disparity) {
  infer_impl(left, right, disparity, nullptr, nullptr);
}
void StereoTRT::infer_with_diagnostics(const cv::Mat& left, const cv::Mat& right,
                                       cv::Mat& disparity, StageTensors& snapshots,
                                       StageTimings* timings) {
  infer_impl(left, right, disparity, &snapshots, timings);
}
void StereoTRT::configure_gpu_cloud(const float* maps, const uint8_t* masks,
                                    const GpuCloudConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (config_.width != 640 || config_.height != 288)
    throw std::invalid_argument("GPU cropped camera requires 640x288 engine");
  if (failed_ || gpu_cloud_)
    throw std::runtime_error("Configure GPU camera once on a healthy runner");
  DeviceScope device(device_id_);
  gpu_cloud_ = std::make_unique<GpuCloud>(maps, masks, config, stream_);
}
cv::Mat StereoTRT::infer_nv12_cloud(const uint8_t* left, size_t ls, const std::array<int, 4>& ll,
                                    const uint8_t* right, size_t rs, const std::array<int, 4>& rl,
                                    const std::function<void(const cv::Mat&)>& image_ready,
                                    bool device_inputs) {
  // infer_impl serializes GPU/context access; geometry is immutable after configure.
  if (!gpu_cloud_)
    throw std::runtime_error("GPU cloud not configured");
  cv::Mat unused;
  infer_impl(
      {}, {}, unused, nullptr, nullptr,
      [&] {
        gpu_cloud_->prepare(
            left, ls, ll, right, rs, rl, static_cast<float*>(buffers_.at("left_float")),
            static_cast<float*>(buffers_.at("right_float")), stream_, device_inputs);
        if (image_ready)
          image_ready(gpu_cloud_->download_prepared_bgr(stream_));
      },
      [&](const float* disparity) {
        gpu_cloud_->finish(disparity, stream_);
        if (threshold_map_ && map_frame_enabled_) {
          if (config_.enable_timing)
            CHECK_CUDA_RUNTIME(cudaEventRecord(events_[6], stream_));
          threshold_map_->enqueue(gpu_cloud_->device_points(), gpu_cloud_->device_count(), stream_);
          if (config_.enable_timing)
            CHECK_CUDA_RUNTIME(cudaEventRecord(events_[7], stream_));
        }
      });
  return unused;
}
void StereoTRT::configure_threshold_map(int side, double resolution, double minimum, double maximum,
                                        double ttl) {
  std::lock_guard<std::mutex> lock(mutex_);
  DeviceScope device(device_id_);
  if (failed_ || !gpu_cloud_ || threshold_map_)
    throw std::runtime_error("Configure threshold map once after GPU cloud setup");
  threshold_map_ = std::make_unique<ThresholdMap>(11520, side, resolution, minimum, maximum, ttl);
}
void StereoTRT::set_threshold_map_pose(const std::array<double, 30>& pose) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failed_ || !threshold_map_)
    throw std::runtime_error("Threshold map not ready");
  threshold_map_->set_pose(pose);
  map_frame_enabled_ = pose[29] != 0;
}
cv::Mat StereoTRT::threshold_map_snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failed_ || !threshold_map_ || !map_frame_enabled_)
    throw std::runtime_error("No current threshold map");
  return threshold_map_->snapshot();
}
cv::Mat StereoTRT::threshold_map_occupancy() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failed_ || !threshold_map_ || !map_frame_enabled_)
    throw std::runtime_error("No current threshold map");
  return threshold_map_->occupancy();
}
cv::Mat StereoTRT::threshold_map_statistics() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failed_ || !threshold_map_ || !map_frame_enabled_)
    throw std::runtime_error("No current threshold map");
  return threshold_map_->statistics();
}
void StereoTRT::enable_gpu_fusion_outputs() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failed_ || !gpu_cloud_)
    throw std::runtime_error("GPU cloud not ready");
  gpu_cloud_->enable_fusion_outputs();
}
cv::Mat StereoTRT::gpu_fusion_depth() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!gpu_cloud_)
    throw std::runtime_error("GPU cloud not configured");
  return gpu_cloud_->fusion_depth();
}
cv::Mat StereoTRT::gpu_fusion_bgr() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!gpu_cloud_)
    throw std::runtime_error("GPU cloud not configured");
  return gpu_cloud_->fusion_bgr();
}
cv::Mat StereoTRT::validate_gpu_pre(const uint8_t* raw, size_t bytes,
                                    const std::array<int, 4>& layout, int eye) {
  std::lock_guard<std::mutex> lock(mutex_);
  DeviceScope device(device_id_);
  if (failed_ || !gpu_cloud_)
    throw std::runtime_error("GPU cloud not ready");
  try {
    return gpu_cloud_->validate_pre(raw, bytes, layout, stream_, eye);
  } catch (...) {
    failed_ = true;
    cudaStreamSynchronize(stream_);
    throw;
  }
}
cv::Mat StereoTRT::validate_gpu_post(const float* disparity, const uint8_t* bgr) {
  std::lock_guard<std::mutex> lock(mutex_);
  DeviceScope device(device_id_);
  if (failed_ || !gpu_cloud_)
    throw std::runtime_error("GPU cloud not ready");
  try {
    return gpu_cloud_->validate_post(disparity, bgr, stream_);
  } catch (...) {
    failed_ = true;
    cudaStreamSynchronize(stream_);
    throw;
  }
}
cv::Mat StereoTRT::gpu_validation_points() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!gpu_cloud_)
    throw std::runtime_error("GPU cloud not configured");
  return gpu_cloud_->points();
}
int StereoTRT::gpu_removed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!gpu_cloud_)
    throw std::runtime_error("GPU cloud not configured");
  return gpu_cloud_->removed();
}
StageTimings StereoTRT::last_timings_ms() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return timings_;
}

void StereoTRT::infer_impl(const cv::Mat& left, const cv::Mat& right, cv::Mat& disparity,
                           StageTensors* snapshots, StageTimings* timings,
                           const std::function<void()>& prepare,
                           const std::function<void(const float*)>& finish) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!prepare) {
    validate_image(left, config_.height, config_.width);
    validate_image(right, config_.height, config_.width);
  }
  if (failed_)
    throw std::runtime_error("Stereo runtime failed previously; recreate it before retrying");
  DeviceScope device(device_id_);
  const size_t pixels = static_cast<size_t>(config_.height) * config_.width;
  const size_t image_bytes = 3 * pixels;
  timings_.clear();
  if (snapshots)
    snapshots->clear();
  const auto begin = std::chrono::steady_clock::now();
  auto mark = [&](size_t i) {
    if (config_.enable_timing)
      CHECK_CUDA_RUNTIME(cudaEventRecord(events_[i], stream_));
  };
  try {
    mark(0);
    if (prepare) {
      prepare();
      for (const char* name : {"left", "right"}) {
        const auto& input = feature_engine_->tensor(name);
        if (input.dtype != DType::kFLOAT)
          throw std::runtime_error("GPU camera requires FLOAT model input");
        feature_engine_->set_input(name, buffers_.at(std::string(name) + "_float"), input.shape,
                                   input.dtype, capacities_.at(std::string(name) + "_float"));
      }
    } else {
      preprocess(left, "left", image_host_);
      preprocess(right, "right", image_host_ + image_bytes);
    }
    mark(1);
    feature_engine_->execute(stream_);
    mark(2);
    float* volume = nullptr;
    nvinfer1::Dims gwc_shape{};
    if (!is_las()) {
      const auto& feature = feature_engine_->tensor("features_left_04");
      const size_t feature_count = TrtEngine::volume(feature.shape);
      const auto& right_feature = feature_engine_->tensor("features_right_04");
      void* left_half = convert("gwc_features_left_04", feature_engine_->get_output(feature.name),
                                feature.dtype, DType::kHALF, feature_count);
      void* right_half =
          convert("gwc_features_right_04", feature_engine_->get_output(right_feature.name),
                  right_feature.dtype, DType::kHALF, feature_count);
      auto left_normalized = static_cast<float*>(buffers_.at("gwc_normalized_features_left_04"));
      auto right_normalized = static_cast<float*>(buffers_.at("gwc_normalized_features_right_04"));
      const int channels = static_cast<int>(feature.shape.d[1]);
      cuda::launch_normalize_groups_pytorch1_compiled(
          static_cast<const __half*>(left_half), left_normalized, 1, channels, config_.height / 4,
          config_.width / 4, config_.cv_group, stream_);
      cuda::launch_normalize_groups_pytorch1_compiled(
          static_cast<const __half*>(right_half), right_normalized, 1, channels, config_.height / 4,
          config_.width / 4, config_.cv_group, stream_);
      volume = static_cast<float*>(buffers_.at("gwc_float"));
      cuda::launch_gwc_pytorch1_compiled(left_normalized, right_normalized, volume, 1, channels,
                                         config_.height / 4, config_.width / 4, config_.cv_group,
                                         config_.max_disp / 4, stream_);
      const auto& gwc_input = post_engine_->tensor("gwc_volume");
      gwc_shape = gwc_input.shape;
      void* gwc_ptr = convert("gwc_input", volume, DType::kFLOAT, gwc_input.dtype,
                              TrtEngine::volume(gwc_input.shape));
      mark(3);
      for (const char* name : feature_names) {
        const auto& src = feature_engine_->tensor(name);
        const auto& dst = post_engine_->tensor(name);
        void* ptr = convert(std::string("post_") + name, feature_engine_->get_output(name),
                            src.dtype, dst.dtype, TrtEngine::volume(src.shape));
        const size_t capacity = src.dtype == dst.dtype
                                    ? feature_engine_->output_capacity(name)
                                    : capacities_.at(std::string("post_") + name);
        post_engine_->set_input(name, ptr, dst.shape, dst.dtype, capacity);
      }
      post_engine_->set_input(
          "gwc_volume", gwc_ptr, gwc_input.shape, gwc_input.dtype,
          capacities_.at(gwc_input.dtype == DType::kHALF ? "gwc_input" : "gwc_float"));
      post_engine_->execute(stream_);
    }
    mark(4);
    const auto& output =
        is_las() ? feature_engine_->tensor("disparity") : post_engine_->tensor("disp");
    void* raw_output =
        is_las() ? feature_engine_->get_output("disparity") : post_engine_->get_output("disp");
    void* output_ptr = convert("disparity_float", raw_output, output.dtype, DType::kFLOAT, pixels);
    if (finish)
      finish(static_cast<const float*>(output_ptr));
    else
      CHECK_CUDA_RUNTIME(cudaMemcpyAsync(disparity_host_, output_ptr, pixels * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream_));
    mark(5);
    CHECK_CUDA_RUNTIME(cudaStreamSynchronize(stream_));
    // Always allocate a fresh owning Mat: old Python outputs must survive future calls.
    if (!finish) {
      cv::Mat result(config_.height, config_.width, CV_32F);
      std::memcpy(result.data, disparity_host_, pixels * sizeof(float));
      disparity = std::move(result);
    } else
      disparity = gpu_cloud_->points();
    const auto end = std::chrono::steady_clock::now();
    if (config_.enable_timing) {
      if (is_las()) {
        float elapsed = 0;
        CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&elapsed, events_[0], events_[1]));
        timings_["preprocess"] = elapsed;
        CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&elapsed, events_[1], events_[4]));
        timings_["las2h"] = elapsed;
        CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&elapsed, events_[4], events_[5]));
        timings_["geometry"] = elapsed;
      } else {
        const std::array<const char*, 5> stages{
            {"preprocess", "feature", "gwc", "post", "geometry"}};
        for (size_t i = 0; i < stages.size(); ++i) {
          float elapsed = 0;
          CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&elapsed, events_[i], events_[i + 1]));
          timings_[stages[i]] = elapsed;
        }
      }
      float total = 0;
      CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&total, events_[0], events_[5]));
      if (threshold_map_ && map_frame_enabled_) {
        float mapping = 0;
        CHECK_CUDA_RUNTIME(cudaEventElapsedTime(&mapping, events_[6], events_[7]));
        timings_["threshold_map"] = mapping;
        timings_["geometry"] -= mapping;
      }
      timings_["gpu_total"] = total;
      timings_["wall"] = std::chrono::duration<double, std::milli>(end - begin).count();
    }
    if (timings)
      *timings = timings_;  // Copy under the same lock as this inference.
    // Downloads happen after the timed inference, so stage timings exclude dump cost.
    if (snapshots) {
      if (!is_las()) {
        for (const auto& output_feature : feature_engine_->outputs())
          snapshot(*snapshots, output_feature.name,
                   feature_engine_->get_output(output_feature.name), output_feature.shape,
                   output_feature.dtype);
        snapshot(*snapshots, "gwc_volume", volume, gwc_shape, DType::kFLOAT);
      }
      snapshot(*snapshots, "disp", output_ptr, output.shape, DType::kFLOAT);
    }
  } catch (...) {
    failed_ = true;
    timings_.clear();
    if (snapshots)
      snapshots->clear();
    // Preserve the original error, but drain queued work before local/host owners die.
    cuda_cleanup(cudaStreamSynchronize(stream_), "drain failed stereo inference");
    throw;
  }
}
}  // namespace ffstereo
