#pragma once
#include <cuda_runtime.h>
// Preserve the original sequential FP32 reduction. Reuse each left sample and
// cooperatively load the overlapping right samples across a disparity tile.
template <int K, int TILE, int BLOCK>
__global__ void gwc_tiled_exact(const float* __restrict__ left, const float* __restrict__ right,
                                float* __restrict__ output, int H, int W, int G, int D) {
  constexpr int PITCH = BLOCK + TILE - 1;
  __shared__ float right_tile[K * PITCH];
  const int bg = blockIdx.y, hw0 = blockIdx.x * BLOCK, hw = hw0 + threadIdx.x;
  const int d0 = blockIdx.z * TILE, hw_total = H * W;
  const size_t base = static_cast<size_t>(bg) * K * hw_total;
  for (int i = threadIdx.x; i < K * PITCH; i += BLOCK) {
    const int k = i / PITCH, x = hw0 - d0 - (TILE - 1) + i % PITCH;
    right_tile[i] =
        (x >= 0 && x < hw_total) ? right[base + static_cast<size_t>(k) * hw_total + x] : 0.f;
  }
  __syncthreads();
  if (hw >= hw_total)
    return;
  float sums[TILE] = {0.f};
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float lv = left[base + static_cast<size_t>(k) * hw_total + hw];
#pragma unroll
    for (int j = 0; j < TILE; ++j) {
      const float rv = right_tile[k * PITCH + threadIdx.x + TILE - 1 - j];
      sums[j] = __fadd_rn(sums[j], __fmul_rn(lv, rv));
    }
  }
  const int w = hw % W;
#pragma unroll
  for (int j = 0; j < TILE; ++j) {
    const int d = d0 + j;
    if (d < D)
      output[(static_cast<size_t>(bg) * D + d) * hw_total + hw] = w >= d ? sums[j] : 0.f;
  }
}
