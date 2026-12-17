// DMA-BUF import follows stereo_dmabuf_bridge_standalone's validated protocol.
// A short device-to-device snapshot allows ACK before inference; no raw CPU copy.
#include <cuda.h>
#include <cudaEGL.h>
#include <cuda_runtime_api.h>
#include <nvbufsurface.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
void driver(CUresult e, const char* operation) {
  if (e != CUDA_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(e));
}
std::mutex import_mutex;
struct Imported {
  cudaStream_t stream{};
  int imported_fd = -1;
  NvBufSurface* surface = nullptr;
  CUgraphicsResource resource = nullptr;
  bool mapped = false;
  ~Imported() {
    if (stream)
      cudaStreamSynchronize(stream);
    if (resource)
      cuGraphicsUnregisterResource(resource);
    if (mapped)
      NvBufSurfaceUnMapEglImage(surface, 0);
    // NvBufSurfaceDestroy closes the FD passed to Import. The transport FD
    // is separately owned by Python until ACK; importing it directly races
    // another receiver reusing that FD number. Import a private duplicate.
    if (surface)
      NvBufSurfaceDestroy(surface);
    else if (imported_fd >= 0)
      close(imported_fd);
  }
};
struct Slot {
  void* data = nullptr;
  bool used = false;
  ~Slot() {
    if (data)
      cudaFree(data);
  }
};
struct Runtime {
  cudaStream_t stream{};
  std::mutex mutex;
  std::vector<std::unique_ptr<Slot>> slots;
  std::string error;
  Runtime() {
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~Runtime() {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
  }
};
struct Lease {
  Runtime* runtime;
  Slot* slot;
};
}  // namespace
extern "C" {
void* ffs_camera_create() noexcept {
  try {
    return new Runtime;
  } catch (...) {
    return nullptr;
  }
}
void ffs_camera_destroy(void* p) noexcept {
  delete static_cast<Runtime*>(p);
}
const char* ffs_camera_error(void* p) noexcept {
  return static_cast<Runtime*>(p)->error.c_str();
}
// meta: gpuId,totalSize,memType,colorFormat; then five attributes per plane.
void* ffs_camera_snapshot(void* handle, int fd, const uint32_t* meta) noexcept {
  auto* r = static_cast<Runtime*>(handle);
  std::lock_guard<std::mutex> lock(r->mutex);
  // NvBufSurface/EGL registration uses process-wide vendor bookkeeping.
  std::lock_guard<std::mutex> import_lock(import_mutex);
  Slot* slot = nullptr;
  try {
    check(cudaSetDevice(0));
    if (fd < 0 || !((meta[4] == 2048 && meta[5] == 1536) || (meta[4] == 2064 && meta[5] == 1552)) ||
        meta[9] != meta[4] / 2 || meta[10] != meta[5] / 2)
      throw std::runtime_error("Unexpected camera plane dimensions");
    Imported imported;
    imported.stream = r->stream;
    imported.imported_fd = fcntl(fd, F_DUPFD_CLOEXEC, 128);
    if (imported.imported_fd < 0)
      throw std::runtime_error("Cannot duplicate camera FD");
    NvBufSurfaceMapParams p{};
    p.num_planes = 2;
    p.gpuId = meta[0];
    p.fd = static_cast<uint64_t>(imported.imported_fd);
    p.totalSize = meta[1];
    p.memType = static_cast<NvBufSurfaceMemType>(meta[2]);
    p.layout = NVBUF_LAYOUT_PITCH;
    p.colorFormat = static_cast<NvBufSurfaceColorFormat>(meta[3]);
    for (int i = 0; i < 2; ++i) {
      p.planes[i].width = meta[4 + 5 * i];
      p.planes[i].height = meta[5 + 5 * i];
      p.planes[i].pitch = meta[6 + 5 * i];
      p.planes[i].offset = meta[7 + 5 * i];
      p.planes[i].psize = meta[8 + 5 * i];
    }
    if (NvBufSurfaceImport(&imported.surface, &p) != 0 || !imported.surface)
      throw std::runtime_error("NvBufSurfaceImport failed");
    if (NvBufSurfaceMapEglImage(imported.surface, 0) != 0)
      throw std::runtime_error("NvBufSurfaceMapEglImage failed");
    imported.mapped = true;
    driver(cuGraphicsEGLRegisterImage(&imported.resource,
                                      imported.surface->surfaceList[0].mappedAddr.eglImage,
                                      CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY),
           "cuGraphicsEGLRegisterImage");
    CUeglFrame frame{};
    driver(cuGraphicsResourceGetMappedEglFrame(&frame, imported.resource, 0, 0),
           "cuGraphicsResourceGetMappedEglFrame");
    if (frame.frameType != CU_EGL_FRAME_TYPE_PITCH || frame.planeCount != 2 ||
        frame.pitch != meta[6] || frame.pitch != meta[11])
      throw std::runtime_error("Unsupported EGL plane layout");
    for (auto& candidate : r->slots)
      if (!candidate->used) {
        slot = candidate.get();
        break;
      }
    if (!slot) {
      if (r->slots.size() >= 12)
        throw std::runtime_error("Camera snapshot pool exhausted");
      auto next = std::make_unique<Slot>();
      check(cudaMalloc(&next->data, 2048 * 1536 * 3 / 2));
      slot = next.get();
      r->slots.push_back(std::move(next));
    }
    slot->used = true;
    int x = (meta[4] - 2048) / 2, y = (meta[5] - 1536) / 2;
    const auto* source_y = static_cast<const uint8_t*>(frame.frame.pPitch[0]) + y * frame.pitch + x;
    const auto* source_uv =
        static_cast<const uint8_t*>(frame.frame.pPitch[1]) + (y / 2) * frame.pitch + x;
    check(cudaMemcpy2DAsync(slot->data, 2048, source_y, frame.pitch, 2048, 1536,
                            cudaMemcpyDeviceToDevice, r->stream));
    check(cudaMemcpy2DAsync(static_cast<uint8_t*>(slot->data) + 2048 * 1536, 2048, source_uv,
                            frame.pitch, 2048, 768, cudaMemcpyDeviceToDevice, r->stream));
    check(cudaStreamSynchronize(r->stream));
    return new Lease{r, slot};
  } catch (const std::exception& e) {
    cudaStreamSynchronize(r->stream);
    if (slot)
      slot->used = false;
    r->error = e.what();
    return nullptr;
  }
}
uintptr_t ffs_camera_pointer(void* p) noexcept {
  return reinterpret_cast<uintptr_t>(static_cast<Lease*>(p)->slot->data);
}
void ffs_camera_release(void* p) noexcept {
  if (!p)
    return;
  auto* l = static_cast<Lease*>(p);
  std::lock_guard<std::mutex> lock(l->runtime->mutex);
  l->slot->used = false;
  delete l;
}
int ffs_camera_download(void* p, void* output) noexcept {
  auto* l = static_cast<Lease*>(p);
  return int(cudaMemcpy(output, l->slot->data, 2048 * 1536 * 3 / 2, cudaMemcpyDeviceToHost));
}
}
