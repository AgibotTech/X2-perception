#include "ffstereo/stereo/inference_trt.h"
#include "nb_type_casters.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <filesystem>
#include <dlfcn.h>
#include <array>
#include <cstring>
#include <utility>
#include <nanobind/stl/array.h>
extern "C" const char* ffstereo_common_abi();
extern "C" const char* ffstereo_gwc_abi();
extern "C" const char* ffstereo_backends_abi();
extern "C" const char* ffstereo_trt_abi();

namespace nb = nanobind;
using namespace ffstereo;

namespace {
nb::dict native_identity() {
  const auto root = std::filesystem::canonical(FFSTEREO_INSTALL_ROOT);
  nb::dict libraries;
  using AbiFunction = const char* (*)();
  const std::array<std::pair<const char*, AbiFunction>, 4> funcs{
      {{"common", ffstereo_common_abi},
       {"gwc", ffstereo_gwc_abi},
       {"backends", ffstereo_backends_abi},
       {"trt", ffstereo_trt_abi}}};
  for (const auto& entry : funcs) {
    if (std::strcmp(entry.second(), FFSTEREO_RUNTIME_ABI) != 0)
      throw std::runtime_error("Mixed native shared-library ABI");
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(entry.second), &info) || !info.dli_fname)
      throw std::runtime_error("Cannot resolve native shared-library path");
    const auto actual = std::filesystem::canonical(info.dli_fname);
    const auto expected = root / "lib" / (std::string("libffstereo_") + entry.first + ".so");
    if (actual != expected)
      throw std::runtime_error("Native library loaded outside pinned install root: " +
                               actual.string());
    libraries[nb::str(entry.first)] = actual.string();
  }
  nb::dict result;
  result["runtime_abi"] = FFSTEREO_RUNTIME_ABI;
  result["build_root"] = root.string();
  result["libraries"] = libraries;
  return result;
}
nb::list engine_io(const TrtEngine& engine) {
  nb::list result;
  auto append = [&](const TensorInfo& info) {
    nb::dict row;
    row["name"] = info.name;
    nb::list shape;
    for (int i = 0; i < info.shape.nbDims; ++i)
      shape.append(static_cast<int>(info.shape.d[i]));
    row["shape"] = shape;
    row["dtype"] = info.dtype == nvinfer1::DataType::kHALF ? "DataType.HALF" : "DataType.FLOAT";
    row["mode"] = info.io_mode == nvinfer1::TensorIOMode::kINPUT ? "TensorIOMode.INPUT"
                                                                 : "TensorIOMode.OUTPUT";
    row["location"] = "DEVICE";
    result.append(row);
  };
  for (const auto& info : engine.inputs())
    append(info);
  for (const auto& info : engine.outputs())
    append(info);
  return result;
}
}  // namespace
NB_MODULE(ffstereo_trt, m) {
  // Keep an owned, immutable snapshot before the camera buffer is ACKed.
  // memcpy must not hold the GIL and delay the other eye or the inference thread.
  m.def("copy_camera_buffer", [](nb::handle source) {
    Py_buffer view{};
    if (PyObject_GetBuffer(source.ptr(), &view, PyBUF_SIMPLE) != 0)
      throw nb::python_error();
    if (view.len <= 0 || view.len > 8 * 1024 * 1024) {
      PyBuffer_Release(&view);
      throw std::runtime_error("Invalid camera buffer size");
    }
    PyObject* result = PyBytes_FromStringAndSize(nullptr, view.len);
    if (!result) {
      PyBuffer_Release(&view);
      throw nb::python_error();
    }
    char* destination = PyBytes_AS_STRING(result);
    {
      nb::gil_scoped_release release;
      std::memcpy(destination, view.buf, static_cast<size_t>(view.len));
    }
    PyBuffer_Release(&view);
    return nb::steal<nb::bytes>(result);
  });
  // Fail at import, before any engine creation, if loader picked old/foreign libs.
  (void)native_identity();
  m.def("native_identity", &native_identity);
  m.doc() = "Torch-free selectable FFS / LAS2-H TensorRT stereo runtime";
  nb::class_<StereoConfig>(m, "StereoConfig")
      .def(nb::init<>())
      .def_rw("model", &StereoConfig::model)
      .def_rw("max_disp", &StereoConfig::max_disp)
      .def_rw("cv_group", &StereoConfig::cv_group)
      .def_rw("normalize_gwc", &StereoConfig::normalize_gwc)
      .def_rw("height", &StereoConfig::height)
      .def_rw("width", &StereoConfig::width)
      .def_rw("enable_post_cuda_graph", &StereoConfig::enable_post_cuda_graph)
      .def_rw("enable_timing", &StereoConfig::enable_timing);

  nb::enum_<Precision>(m, "Precision")
      .value("FP32", Precision::FP32)
      .value("FP16", Precision::FP16)
      .value("INT8", Precision::INT8)
      .export_values();
  nb::class_<BuildOptions>(m, "BuildOptions")
      .def(nb::init<>())
      .def_rw("precision", &BuildOptions::precision)
      .def_rw("workspace_size", &BuildOptions::workspace_size)
      .def_rw("calibration_path", &BuildOptions::calibration_path)
      .def_rw("calibration_batch_sz", &BuildOptions::calibration_batch_sz)
      .def_rw("device_id", &BuildOptions::device_id)
      .def_rw("feature_engine_path", &BuildOptions::feature_engine_path)
      .def_rw("max_disp", &BuildOptions::max_disp)
      .def_rw("cv_group", &BuildOptions::cv_group)
      .def_rw("normalize_gwc", &BuildOptions::normalize_gwc);
  m.def("onnx2engine", &onnx2engine, nb::arg("onnx_path"), nb::arg("engine_path"),
        nb::arg("options") = BuildOptions{}, nb::call_guard<nb::gil_scoped_release>(),
        "Optional explicit builder; disabled in runtime-only builds. No INT8 calibration.");

  nb::class_<GpuCloudConfig>(m, "GpuCloudConfig")
      .def(nb::init<>())
      .def_rw("fx", &GpuCloudConfig::fx)
      .def_rw("fy", &GpuCloudConfig::fy)
      .def_rw("cx", &GpuCloudConfig::cx)
      .def_rw("cy", &GpuCloudConfig::cy)
      .def_rw("fb", &GpuCloudConfig::fb)
      .def_rw("near_m", &GpuCloudConfig::near_m)
      .def_rw("far_m", &GpuCloudConfig::far_m)
      .def_rw("edge_tau", &GpuCloudConfig::edge_tau)
      .def_rw("stride", &GpuCloudConfig::stride)
      .def_rw("edge_k", &GpuCloudConfig::edge_k)
      .def_rw("edge_enabled", &GpuCloudConfig::edge_enabled)
      .def_rw("isolated_only", &GpuCloudConfig::isolated_only);
  using Maps = nb::ndarray<nb::numpy, const float, nb::ndim<4>, nb::c_contig, nb::device::cpu>;
  using Masks = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
  using Depth = nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
  using Image = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
  auto infer = [](StereoTRT& self, const cv::Mat& left, const cv::Mat& right) {
    cv::Mat disparity;
    {
      nb::gil_scoped_release release;
      self.infer(left, right, disparity);
    }
    return disparity;
  };
  nb::class_<ThresholdMap>(m, "ThresholdMap")
      .def(nb::init<int, int, double, double, double, double>())
      .def(
          "validate_points",
          [](ThresholdMap& self,
             nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> points,
             const std::array<double, 30>& pose) {
            if (points.shape(1) != 4)
              throw std::invalid_argument("Expected packed Nx4 float points");
            std::vector<float> copy(points.data(), points.data() + points.size());
            nb::gil_scoped_release release;
            self.validate_points(copy.data(), points.shape(0), pose);
          },
          nb::arg("points").noconvert(), nb::arg("pose"))
      .def("snapshot", &ThresholdMap::snapshot)
      .def("occupancy", &ThresholdMap::occupancy)
      .def("statistics", &ThresholdMap::statistics);
  nb::class_<StereoTRT>(m, "StereoTRT")
      .def(nb::init<const std::string&, const std::string&, const StereoConfig&, int>(),
           nb::arg("feature_engine_path"), nb::arg("post_engine_path"),
           nb::arg("config") = StereoConfig{}, nb::arg("device_id") = 0,
           nb::call_guard<nb::gil_scoped_release>())
      .def("infer", infer, nb::arg("left").noconvert(), nb::arg("right").noconvert(),
           "Exact contiguous CPU BGR uint8 [H,W,3] (H/W from StereoConfig) -> owning CPU float32 "
           "disparity [H,W].")
      .def("__call__", infer, nb::arg("left").noconvert(), nb::arg("right").noconvert())
      .def(
          "infer_with_diagnostics",
          [](StereoTRT& self, const cv::Mat& left, const cv::Mat& right) {
            cv::Mat disparity;
            StageTensors snapshots;
            StageTimings timings;
            {
              nb::gil_scoped_release release;
              self.infer_with_diagnostics(left, right, disparity, snapshots, &timings);
            }
            nb::dict tensors;
            for (const auto& entry : snapshots)
              tensors[nb::str(entry.first.c_str())] = nb::cast(entry.second);
            return nb::make_tuple(nb::cast(disparity), tensors, nb::cast(timings));
          },
          nb::arg("left").noconvert(), nb::arg("right").noconvert(),
          "Return (disparity, FP32 CPU stage tensors, timing_ms). Dumps exclude timing; no file "
          "writes.")
      .def(
          "configure_gpu_cloud",
          [](StereoTRT& self, Maps maps, Masks masks, const GpuCloudConfig& config) {
            if (maps.shape(0) != 2 || maps.shape(1) != 768 || maps.shape(2) != 1024 ||
                maps.shape(3) != 2 || masks.shape(0) != 2 || masks.shape(1) != 288 ||
                masks.shape(2) != 640)
              throw std::invalid_argument("GPU geometry dimensions mismatch");
            // Clone before GIL release; asynchronous work cannot observe caller mutation.
            std::vector<float> mc(maps.data(), maps.data() + maps.size());
            std::vector<uint8_t> sc(masks.data(), masks.data() + masks.size());
            GpuCloudConfig copy = config;
            nb::gil_scoped_release release;
            self.configure_gpu_cloud(mc.data(), sc.data(), copy);
          },
          nb::arg("maps").noconvert(), nb::arg("masks").noconvert(), nb::arg("config"))
      .def("infer_nv12_cloud",
           [](StereoTRT& self, nb::bytes left, const std::array<int, 4>& ll, nb::bytes right,
              const std::array<int, 4>& rl) {
             // Python bytes are immutable. The arguments own them until all stream work completes.
             const auto* lp = reinterpret_cast<const uint8_t*>(left.c_str());
             const auto* rp = reinterpret_cast<const uint8_t*>(right.c_str());
             size_t ls = left.size(), rs = right.size();
             cv::Mat result;
             {
               nb::gil_scoped_release release;
               result = self.infer_nv12_cloud(lp, ls, ll, rp, rs, rl);
             }
             return result;
           })
      .def("infer_nv12_cloud_early",
           [](StereoTRT& self, nb::bytes left, const std::array<int, 4>& ll, nb::bytes right,
              const std::array<int, 4>& rl, nb::callable ready) {
             const auto* lp = reinterpret_cast<const uint8_t*>(left.c_str());
             const auto* rp = reinterpret_cast<const uint8_t*>(right.c_str());
             size_t ls = left.size(), rs = right.size();
             cv::Mat result;
             {
               nb::gil_scoped_release release;
               result = self.infer_nv12_cloud(lp, ls, ll, rp, rs, rl, [&](const cv::Mat& image) {
                 nb::gil_scoped_acquire acquire;
                 auto storage = std::make_unique<cv::Mat>(image);
                 nb::capsule owner(storage.get(),
                                   [](void* p) noexcept { delete static_cast<cv::Mat*>(p); });
                 auto* held = storage.release();
                 ready(nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>, nb::device::cpu>(
                     held->data, {size_t(image.rows), size_t(image.cols), size_t(3)}, owner));
               });
             }
             return result;
           })
      .def(
          "infer_device_nv12_cloud",
          [](StereoTRT& self, uintptr_t left, uintptr_t right, nb::object ready) {
            const std::array<int, 4> layout{0, 2048, 2048 * 1536, 2048};
            constexpr size_t bytes = 2048 * 1536 * 3 / 2;
            if (!left || !right)
              throw std::invalid_argument("Null camera snapshot");
            std::function<void(const cv::Mat&)> callback;
            if (!ready.is_none())
              callback = [&](const cv::Mat& image) {
                nb::gil_scoped_acquire acquire;
                auto storage = std::make_unique<cv::Mat>(image);
                nb::capsule owner(storage.get(),
                                  [](void* p) noexcept { delete static_cast<cv::Mat*>(p); });
                auto* held = storage.release();
                ready(nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>, nb::device::cpu>(
                    held->data, {size_t(image.rows), size_t(image.cols), size_t(3)}, owner));
              };
            cv::Mat result;
            {
              nb::gil_scoped_release release;
              result = self.infer_nv12_cloud(reinterpret_cast<const uint8_t*>(left), bytes, layout,
                                             reinterpret_cast<const uint8_t*>(right), bytes, layout,
                                             callback, true);
            }
            return result;
          },
          nb::arg("left"), nb::arg("right"), nb::arg("ready") = nb::none())
      .def("configure_threshold_map", &StereoTRT::configure_threshold_map,
           nb::call_guard<nb::gil_scoped_release>())
      .def("set_threshold_map_pose", &StereoTRT::set_threshold_map_pose)
      .def("threshold_map_snapshot", &StereoTRT::threshold_map_snapshot)
      .def("threshold_map_occupancy", &StereoTRT::threshold_map_occupancy)
      .def("threshold_map_statistics", &StereoTRT::threshold_map_statistics)
      .def("enable_gpu_fusion_outputs", &StereoTRT::enable_gpu_fusion_outputs)
      .def("gpu_fusion_depth", &StereoTRT::gpu_fusion_depth)
      .def("gpu_fusion_bgr",
           [](StereoTRT& self) {
             auto storage = std::make_unique<cv::Mat>(self.gpu_fusion_bgr());
             if (storage->type() != CV_8UC3 || !storage->isContinuous())
               throw std::runtime_error("Fusion image must be contiguous BGR uint8");
             const size_t rows = storage->rows, cols = storage->cols;
             nb::capsule owner(storage.get(),
                               [](void* p) noexcept { delete static_cast<cv::Mat*>(p); });
             auto* held = storage.release();
             return nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>, nb::device::cpu>(
                 held->data, {rows, cols, 3}, owner);
           })
      .def("validate_gpu_pre",
           [](StereoTRT& self, nb::bytes raw, const std::array<int, 4>& layout, int eye) {
             const auto* data = reinterpret_cast<const uint8_t*>(raw.c_str());
             size_t size = raw.size();
             cv::Mat result;
             {
               nb::gil_scoped_release release;
               result = self.validate_gpu_pre(data, size, layout, eye);
             }
             return result;
           })
      .def(
          "validate_gpu_post",
          [](StereoTRT& self, Depth disp, Image bgr) {
            if (disp.shape(0) != 288 || disp.shape(1) != 640 || bgr.shape(0) != 288 ||
                bgr.shape(1) != 640 || bgr.shape(2) != 3)
              throw std::invalid_argument("GPU postprocess input dimensions mismatch");
            std::vector<float> dc(disp.data(), disp.data() + disp.size());
            std::vector<uint8_t> bc(bgr.data(), bgr.data() + bgr.size());
            cv::Mat result;
            {
              nb::gil_scoped_release release;
              result = self.validate_gpu_post(dc.data(), bc.data());
            }
            return result;
          },
          nb::arg("disp").noconvert(), nb::arg("bgr").noconvert())
      .def("gpu_validation_points", &StereoTRT::gpu_validation_points)
      .def("gpu_removed", &StereoTRT::gpu_removed)
      .def("engine_io",
           [](const StereoTRT& self) {
             nb::dict result;
             if (self.is_las()) {
               result["las2h"] = engine_io(self.feature_engine());
             } else {
               result["feature"] = engine_io(self.feature_engine());
               result["post"] = engine_io(self.post_engine());
             }
             return result;
           })
      .def("last_timings_ms", &StereoTRT::last_timings_ms);
}
