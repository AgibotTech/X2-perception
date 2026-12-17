#pragma once
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace ffstereo {
namespace cuda {

// Actual compiled officialpytorch1 semantics, not eager HALF intermediates:
// HALF source -> FLOAT group norm max1e-12 -> FLOAT normalized values/product/sum.
// Caller-owned normalized buffers are allocated once, never in the hot path.
void launch_normalize_groups_pytorch1_compiled(const __half* input, float* output, int B, int C,
                                               int H, int W, int num_groups, cudaStream_t stream);
// Normalized FLOAT NCHW -> [B,G,D,H,W] FLOAT. Groups are contiguous channel
// blocks; w<d exactly zero. No extra final HALF store (compiled output is FLOAT).
void launch_gwc_pytorch1_compiled(const float* normalized_left, const float* normalized_right,
                                  float* output, int B, int C, int H, int W, int num_groups,
                                  int max_disp, cudaStream_t stream);

void launch_float_to_half(const float* src, __half* dst, size_t count, cudaStream_t stream);
void launch_half_to_float(const __half* src, float* dst, size_t count, cudaStream_t stream);
// Raw [0,255] RGB values; ImageNet normalization lives inside feature ONNX.
void launch_bgr2rgb_nchw(const uint8_t* src, float* dst, int H, int W, cudaStream_t stream);

}  // namespace cuda
}  // namespace ffstereo
