#include "ffstereo/stereo/gwc_volume.h"
#include "ffstereo/utils/common.h"
#include <climits>
#include <cmath>
#include "gwc_tiled.cuh"
extern "C" const char* ffstereo_gwc_abi() {
  return FFSTEREO_RUNTIME_ABI;
}
// Actual official compiledpytorch1 semantics, established from Inductor cache
// csh7cexoo3vn2gxunknkmuwilrowc5ir67emadiieseidmauflxy.py and saved stage arrays:
// HALF source features; FLOAT norm clamp1e-12/division/product/reduction/output.
// The compiler eliminates eager HALF normalization/product/final stores.
// Normalize once per group/pixel instead of duplicating per disparity. Native
// sequential reduction ordering must still pass actual GPU stage parity.

namespace ffstereo {
namespace cuda {

__global__ void normalize_groups_pytorch1_compiled_kernel(const __half* input, float* output, int C,
                                                          int H, int W, int G, int K) {
  const int hw = blockIdx.x * blockDim.x + threadIdx.x;
  if (hw >= H * W)
    return;
  const int b = blockIdx.y / G;
  const int g = blockIdx.y % G;
  float squared = 0.0f;
  for (int k = 0; k < K; ++k) {
    const size_t idx = (static_cast<size_t>(b) * C + g * K + k) * H * W + hw;
    const float v = __half2float(input[idx]);
    squared = __fadd_rn(squared, __fmul_rn(v, v));
  }
  const float denom = fmaxf(sqrtf(squared), 1e-12f);
  for (int k = 0; k < K; ++k) {
    const size_t idx = (static_cast<size_t>(b) * C + g * K + k) * H * W + hw;
    // Never round norm to HALF or add epsilon to a product of norms.
    output[idx] = __fdiv_rn(__half2float(input[idx]), denom);
  }
}

__global__ void gwc_pytorch1_compiled_kernel(const float* left, const float* right, float* output,
                                             int C, int H, int W, int G, int D, int K) {
  const int hw = blockIdx.x * blockDim.x + threadIdx.x;
  if (hw >= H * W)
    return;
  const int b = blockIdx.y / G;
  const int g = blockIdx.y % G;
  const int d = blockIdx.z;
  const int w = hw % W;
  const size_t out_idx = ((static_cast<size_t>(b) * G + g) * D + d) * H * W + hw;
  if (w < d) {
    output[out_idx] = 0.0f;
    return;
  }
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    const size_t idx = (static_cast<size_t>(b) * C + g * K + k) * H * W + hw;
    // Actual compiled kernel keeps both normalized values and product FLOAT.
    const float product = __fmul_rn(left[idx], right[idx - d]);
    sum = __fadd_rn(sum, product);
  }
  output[out_idx] = sum;
}

void launch_normalize_groups_pytorch1_compiled(const __half* input, float* output, int B, int C,
                                               int H, int W, int G, cudaStream_t stream) {
  if (!input || !output || static_cast<const void*>(input) == static_cast<const void*>(output) ||
      B <= 0 || C <= 0 || H <= 0 || W <= 0 || G <= 0 || C % G != 0 ||
      static_cast<int64_t>(H) * W > INT_MAX || static_cast<int64_t>(B) * G > 65535)
    throw std::invalid_argument("Invalid pytorch1 normalization pointers/dimensions");
  const dim3 grid((static_cast<size_t>(H) * W + 255) / 256, B * G);
  normalize_groups_pytorch1_compiled_kernel<<<grid, 256, 0, stream>>>(input, output, C, H, W, G,
                                                                      C / G);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
}

void launch_gwc_pytorch1_compiled(const float* normalized_left, const float* normalized_right,
                                  float* output, int B, int C, int H, int W, int G, int D,
                                  cudaStream_t stream) {
  if (!normalized_left || !normalized_right || !output || B <= 0 || C <= 0 || H <= 0 || W <= 0 ||
      G <= 0 || D <= 0 || C % G != 0 || static_cast<int64_t>(H) * W > INT_MAX ||
      static_cast<int64_t>(B) * G > 65535 || D > 65535)
    throw std::invalid_argument("Invalid pytorch1 GWC pointers/dimensions/group divisibility");
  (void)checked_product(checked_product(checked_product(static_cast<size_t>(B), G), D),
                        checked_product(static_cast<size_t>(H), W));
  if (C == 224 && G == 8 && ((H == 120 && W == 160) || (H == 72 && W == 160)) && D == 48) {
    // Same sequential FP32 mul/add as the accepted kernel; tile only memory reads.
    const dim3 grid((static_cast<size_t>(H) * W + 127) / 128, B * G, (D + 11) / 12);
    gwc_tiled_exact<28, 12, 128>
        <<<grid, 128, 0, stream>>>(normalized_left, normalized_right, output, H, W, G, D);
  } else {
    const dim3 grid((static_cast<size_t>(H) * W + 255) / 256, B * G, D);
    gwc_pytorch1_compiled_kernel<<<grid, 256, 0, stream>>>(normalized_left, normalized_right,
                                                           output, C, H, W, G, D, C / G);
  }
  CHECK_CUDA_RUNTIME(cudaGetLastError());
}

template <typename Src, typename Dst>
__global__ void convert_kernel(const Src* src, Dst* dst, size_t count) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    dst[i] = static_cast<Dst>(src[i]);
}

template <typename Src, typename Dst>
void launch_convert(const Src* src, Dst* dst, size_t count, cudaStream_t stream) {
  if (!src || !dst || count == 0)
    throw std::invalid_argument("Invalid conversion buffer/count");
  const size_t blocks = (count - 1) / 256 + 1;
  const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
  convert_kernel<<<grid, 256, 0, stream>>>(src, dst, count);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
}
void launch_float_to_half(const float* src, __half* dst, size_t count, cudaStream_t stream) {
  launch_convert(src, dst, count, stream);
}
void launch_half_to_float(const __half* src, float* dst, size_t count, cudaStream_t stream) {
  launch_convert(src, dst, count, stream);
}

__global__ void bgr2rgb_nchw_kernel(const uint8_t* src, float* dst, int H, int W) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int pixels = H * W;
  if (i >= pixels)
    return;
  dst[i] = static_cast<float>(src[3 * i + 2]);
  dst[pixels + i] = static_cast<float>(src[3 * i + 1]);
  dst[2 * pixels + i] = static_cast<float>(src[3 * i]);
}
void launch_bgr2rgb_nchw(const uint8_t* src, float* dst, int H, int W, cudaStream_t stream) {
  if (!src || !dst || H <= 0 || W <= 0 || static_cast<int64_t>(H) * W > INT_MAX / 3)
    throw std::invalid_argument("Invalid image conversion buffer/dimensions");
  bgr2rgb_nchw_kernel<<<(H * W + 255) / 256, 256, 0, stream>>>(src, dst, H, W);
  CHECK_CUDA_RUNTIME(cudaGetLastError());
}
}  // namespace cuda
}  // namespace ffstereo
