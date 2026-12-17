// Point, ground-plane and history arithmetic remains on CUDA.
// Only 30 pose/control scalars enter; only finished wire maps/statistics leave.
#include <cmath>
#include <cstring>
#include <cub/cub.cuh>
#include <stdexcept>
#include <vector>

#include "ffstereo/stereo/threshold_map.h"

namespace ffstereo {
namespace {
void check(cudaError_t value) {
  if (value != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(value));
}
struct State {
  float z, variance, semantic, free;
  double seen, x, y;
};
struct Ground {
  double history[5], value;
  int size, cursor;
};
struct Pose {
  double v[30];
};
__device__ State empty_state() {
  return {NAN, INFINITY, 0, 0, -INFINITY, NAN, NAN};
}
__device__ int cell_index(double x, double y, const Pose &p, int n,
                          double res) {
  int i = __double2int_rn((p.v[24] + (n - 1) * res / 2 - x) / res);
  int j = __double2int_rn((p.v[25] + (n - 1) * res / 2 - y) / res);
  return i >= 0 && j >= 0 && i < n && j < n ? i * n + j : -1;
}
__global__ void initialize(State* state, Ground* ground, int cells) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < cells)
    state[c] = empty_state();
  if (!c) {
    ground->size = 0;
    ground->cursor = 0;
    ground->value = NAN;
  }
}
__global__ void history_targets(const State *old, int *target, double2 *xy,
                                int *winner, const Pose *pose, int n,
                                double res) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n * n)
    return;
  const Pose& p = *pose;
  target[c] = -1;
  if (p.v[28] || !isfinite(old[c].x) || !isfinite(old[c].y))
    return;
  double x = old[c].x * p.v[12] + old[c].y * p.v[13] + p.v[21];
  double y = old[c].x * p.v[15] + old[c].y * p.v[16] + p.v[22];
  int k = cell_index(x, y, p, n, res);
  if (k < 0)
    return;
  target[c] = k;
  xy[c] = make_double2(x, y);
  int previous = atomicAdd(winner + k, 0);
  while (true) {
    bool better = previous < 0;
    if (!better) {
      const State a = old[c], b = old[previous];
      better = a.seen > b.seen || (a.seen == b.seen &&
                                   (a.z > b.z || (a.z == b.z && c > previous)));
    }
    if (!better)
      break;
    int found = atomicCAS(winner + k, previous, c);
    if (found == previous)
      break;
    previous = found;
  }
}
__global__ void history_move(const State *old, State *next, const int *winner,
                             const double2 *xy, const Pose *pose,
                             Ground *ground, int cells, double ttl) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells)
    return;
  const Pose& p = *pose;
  State s = empty_state();
  int w = winner[c];
  if (!p.v[28] && w >= 0) {
    s = old[w];
    s.x = xy[w].x;
    s.y = xy[w].y;
    if (isfinite(s.z))
      s.z += p.v[23];
  }
  s.semantic *= .98f;
  s.free *= .98f;
  if (isfinite(s.variance))
    s.variance = fminf(s.variance + .002f, .1f);
  if (p.v[26] - s.seen > ttl &&
      (isfinite(s.z) || s.semantic != 0 || s.free != 0))
    s = empty_state();
  next[c] = s;
  if (!c) {
    if (p.v[28]) {
      ground->size = 0;
      ground->cursor = 0;
      ground->value = NAN;
    } else {
      for (int k = 0; k < ground->size; ++k)
        ground->history[k] += p.v[23];
      if (isfinite(ground->value))
        ground->value += p.v[23];
    }
  }
}
__global__ void transform(const float4 *input, const int *count, float3 *xyz,
                          float *heights, int *keys, int *counters,
                          const Pose *pose, int capacity, int n, double res) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= capacity)
    return;
  keys[c] = -1;
  heights[c] = INFINITY;
  if (c >= *count)
    return;
  float4 v = input[c];
  if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || v.z < .2f ||
      v.z > 10.f)
    return;
  const Pose& p = *pose;
  // Match the reference's float64 transform followed by float32 rounding.
  float3 q = make_float3(v.x * p.v[0] + v.y * p.v[1] + v.z * p.v[2] + p.v[9],
                         v.x * p.v[3] + v.y * p.v[4] + v.z * p.v[5] + p.v[10],
                         v.x * p.v[6] + v.y * p.v[7] + v.z * p.v[8] + p.v[11]);
  // NumPy world_to_grid keeps float32 point-array arithmetic, including
  // rounding at half-cell boundaries. History coordinates remain float64.
  float edge_x = float(p.v[24] + (n - 1) * res / 2),
        edge_y = float(p.v[25] + (n - 1) * res / 2);
  int i = __float2int_rn((edge_x - q.x) / float(res));
  int j = __float2int_rn((edge_y - q.y) / float(res));
  int k = (i >= 0 && j >= 0 && i < n && j < n) ? i * n + j : -1;
  if (k < 0)
    return;
  xyz[c] = q;
  keys[c] = k;
  heights[c] = q.z;
  atomicAdd(counters, 1);
}
__global__ void estimate_ground(const float *sorted, const int *counters,
                                Ground *ground, double *stats) {
  if (threadIdx.x || blockIdx.x)
    return;
  int count = counters[0];
  double raw = NAN;
  if (count) {
    double rank = (count - 1) * .1;
    int lo = int(floor(rank)), hi = int(ceil(rank));
    raw = double(sorted[lo]) + (double(sorted[hi]) - sorted[lo]) * (rank - lo);
    ground->history[ground->cursor] = raw;
    ground->cursor = (ground->cursor + 1) % 5;
    ground->size = min(ground->size + 1, 5);
    double values[5];
    for (int i = 0; i < ground->size; ++i)
      values[i] = ground->history[i];
    for (int i = 1; i < ground->size; ++i)
      for (int j = i; j > 0 && values[j] < values[j - 1]; --j) {
        double x = values[j];
        values[j] = values[j - 1];
        values[j - 1] = x;
      }
    int m = ground->size;
    ground->value = (values[(m - 1) / 2] + values[m / 2]) * .5;
  }
  stats[0] = raw;
  stats[1] = ground->value;
  stats[2] = count;
}
// Fit z = ax + by + c directly from device points. RANSAC excludes vertical
// surfaces and high seeds; robust refinement uses only plane inliers.
struct PlaneCandidate {
  double a, b, c;
  int support;
};
constexpr int kPlaneCandidates = 256;
constexpr double kPlaneTolerance = .035;
constexpr double kMaximumSlope = .466307658;  // tan(25 degrees)
__device__ unsigned random_index(unsigned& seed, int capacity) {
  seed = seed * 1664525u + 1013904223u;
  return seed % unsigned(capacity);
}
__device__ int ground_seed(const float3 *xyz, const int *keys, int capacity,
                           double floor_height, unsigned &seed) {
  for (int attempt = 0; attempt < 64; ++attempt) {
    int i = random_index(seed, capacity);
    if (keys[i] >= 0 && xyz[i].z <= floor_height + .15)
      return i;
  }
  return -1;
}
__global__ void plane_candidates(const float3 *xyz, const int *keys,
                                 int capacity, const Ground *ground,
                                 PlaneCandidate *candidates) {
  int h = blockIdx.x;
  __shared__ PlaneCandidate candidate;
  if (!threadIdx.x) {
    candidate = {0, 0, ground->value, -1};
    unsigned seed = unsigned(h + 1) * 2654435761u;
    for (int attempt = 0; attempt < 8; ++attempt) {
      int i = ground_seed(xyz, keys, capacity, ground->value, seed),
          j = ground_seed(xyz, keys, capacity, ground->value, seed),
          k = ground_seed(xyz, keys, capacity, ground->value, seed);
      if (i < 0 || j < 0 || k < 0)
        continue;
      float3 p = xyz[i], q = xyz[j], r = xyz[k];
      double dx = double(q.x) - p.x, dy = double(q.y) - p.y,
             ex = double(r.x) - p.x, ey = double(r.y) - p.y;
      double det = dx * ey - dy * ex;
      if (fabs(det) < .05)
        continue;
      double dz = double(q.z) - p.z, ez = double(r.z) - p.z;
      double a = (dz * ey - dy * ez) / det, b = (dx * ez - dz * ex) / det;
      double c = p.z - a * p.x - b * p.y;
      if (a * a + b * b > kMaximumSlope * kMaximumSlope ||
          c > ground->value + 3 || c < ground->value - 3)
        continue;
      candidate = {a, b, c, 0};
      break;
    }
  }
  __syncthreads();
  int count = 0;
  double scale =
      sqrt(1 + candidate.a * candidate.a + candidate.b * candidate.b);
  if (candidate.support >= 0)
    for (int i = threadIdx.x; i < capacity; i += blockDim.x)
      if (keys[i] >= 0 &&
          fabs(xyz[i].z - candidate.a * xyz[i].x - candidate.b * xyz[i].y -
                               candidate.c) <= kPlaneTolerance * scale)
        ++count;
  using Reduction = cub::BlockReduce<int, 128>;
  __shared__ typename Reduction::TempStorage storage;
  int support = Reduction(storage).Sum(count);
  if (!threadIdx.x) {
    candidate.support = support;
    candidates[h] = candidate;
  }
}
__global__ void select_plane(const PlaneCandidate *candidates,
                             const int *counters, const Ground *ground,
                             PlaneCandidate *plane) {
  if (threadIdx.x || blockIdx.x)
    return;
  PlaneCandidate best{0, 0, ground->value, 0};
  for (int i = 0; i < kPlaneCandidates; ++i)
    if (candidates[i].support > best.support)
      best = candidates[i];
  // Insufficient support keeps the horizontal percentile fallback.
  if (best.support < max(64, counters[0] / 10))
    best = {0, 0, ground->value, 0};
  *plane = best;
}
__global__ void refine_plane(const float3* xyz, const int* keys, int capacity,
                             PlaneCandidate* plane, double* stats) {
  int t = threadIdx.x;
  PlaneCandidate p = *plane;
  __shared__ double sums[9][128];
  double local[9] = {};
  double scale = sqrt(1 + p.a * p.a + p.b * p.b);
  if (p.support)
    for (int i = t; i < capacity; i += blockDim.x) {
      if (keys[i] < 0)
        continue;
      double x = xyz[i].x, y = xyz[i].y, z = xyz[i].z;
      if (fabs(z - p.a * x - p.b * y - p.c) > kPlaneTolerance * scale)
        continue;
      double v[9] = {1, x, y, z, x * x, x * y, y * y, x * z, y * z};
      for (int k = 0; k < 9; ++k)
        local[k] += v[k];
    }
  for (int k = 0; k < 9; ++k)
    sums[k][t] = local[k];
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      for (int k = 0; k < 9; ++k)
        sums[k][t] += sums[k][t + stride];
    __syncthreads();
  }
  if (!t) {
    double n = sums[0][0];
    if (n >= 64) {
      double x = sums[1][0] / n, y = sums[2][0] / n, z = sums[3][0] / n;
      double xx = sums[4][0] / n - x * x, xy = sums[5][0] / n - x * y,
             yy = sums[6][0] / n - y * y, xz = sums[7][0] / n - x * z,
             yz = sums[8][0] / n - y * z, det = xx * yy - xy * xy;
      if (det > 1e-5) {
        double a = (xz * yy - yz * xy) / det, b = (yz * xx - xz * xy) / det;
        if (a * a + b * b <= kMaximumSlope * kMaximumSlope)
          *plane = {a, b, z - a * x - b * y, int(n)};
      }
    }
    stats[1] = plane->c;
  }
}
__device__ double plane_height(const float3 &point,
                               const PlaneCandidate &plane) {
  return (point.z - plane.a * point.x - plane.b * point.y - plane.c) /
         sqrt(1 + plane.a * plane.a + plane.b * plane.b);
}

// One plane per ~1 m tile. Only planes connected to the observed global
// ground through continuous shared edges may replace the global reference.
constexpr int kTileCells = 10;
__global__ void local_planes(const float3 *xyz, const int *keys, int capacity,
                             PlaneCandidate *local, int n) {
  int tiles = (n + kTileCells - 1) / kTileCells;
  int tile = blockIdx.x;
  int thread = threadIdx.x;
  __shared__ double sums[9][128];
  __shared__ PlaneCandidate result;
  double v[9] = {};
  for (int i = thread; i < capacity; i += blockDim.x) {
    int k = keys[i];
    if (k < 0 || (k / n / kTileCells) * tiles + k % n / kTileCells != tile)
      continue;
    double x = xyz[i].x, y = xyz[i].y, z = xyz[i].z;
    double a[9] = {1, x, y, z, x * x, x * y, y * y, x * z, y * z};
    for (int j = 0; j < 9; ++j)
      v[j] += a[j];
  }
  for (int j = 0; j < 9; ++j)
    sums[j][thread] = v[j];
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (thread < stride)
      for (int j = 0; j < 9; ++j)
        sums[j][thread] += sums[j][thread + stride];
    __syncthreads();
  }
  if (!thread) {
    for (int j = 0; j < 9; ++j)
      v[j] = sums[j][0];
    PlaneCandidate plane{0, 0, NAN, 0};
    if (v[0] >= 32) {
      double x = v[1] / v[0], y = v[2] / v[0], z = v[3] / v[0];
      double xx = v[4] / v[0] - x * x, xy = v[5] / v[0] - x * y,
             yy = v[6] / v[0] - y * y;
      double xz = v[7] / v[0] - x * z, yz = v[8] / v[0] - y * z,
             det = xx * yy - xy * xy;
      if (det > 1e-5) {
        double a = (xz * yy - yz * xy) / det, b = (yz * xx - xz * xy) / det;
        if (a * a + b * b <= kMaximumSlope * kMaximumSlope) {
          plane = {a, b, z - a * x - b * y, int(v[0])};
        }
      }
    }
    result = plane;
  }
  __syncthreads();
  int inliers = 0;
  if (result.support)
    for (int i = thread; i < capacity; i += blockDim.x) {
      int k = keys[i];
      if (k >= 0 && (k / n / kTileCells) * tiles + k % n / kTileCells == tile &&
          fabs(xyz[i].z - result.a * xyz[i].x - result.b * xyz[i].y -
               result.c) <=
              .02 * sqrt(1 + result.a * result.a + result.b * result.b))
        ++inliers;
    }
  using Reduction = cub::BlockReduce<int, 128>;
  __shared__ typename Reduction::TempStorage storage;
  int support = Reduction(storage).Sum(inliers);
  if (!thread) {
    if (support < .95 * result.support)
      result.support = 0;
    local[tile] = result;
  }
}
__device__ double height_at(const PlaneCandidate &p, double x, double y) {
  return p.a * x + p.b * y + p.c;
}
__global__ void connect_local_planes(const PlaneCandidate *local,
                                     const PlaneCandidate *global,
                                     int *accepted, const Pose *pose, int n,
                                     double res) {
  if (threadIdx.x || blockIdx.x)
    return;
  int tiles = (n + kTileCells - 1) / kTileCells;
  double edge_x = pose->v[24] + (n - 1) * res / 2,
         edge_y = pose->v[25] + (n - 1) * res / 2;
  // Seed only supported local planes agreeing with the global ground near their
  // centers.
  for (int t = 0; t < tiles * tiles; ++t) {
    double x = edge_x - (t / tiles * kTileCells + 4.5) * res;
    double y = edge_y - (t % tiles * kTileCells + 4.5) * res;
    accepted[t] =
        local[t].support && global->support &&
        fabs(height_at(local[t], x, y) - height_at(*global, x, y)) < .02 &&
        hypot(local[t].a - global->a, local[t].b - global->b) < .1;
  }
  for (int pass = 0; pass < tiles * tiles; ++pass) {
    bool changed = false;
    for (int t = 0; t < tiles * tiles; ++t) {
      if (accepted[t] || !local[t].support)
        continue;
      int row = t / tiles, col = t % tiles;
      for (int d = 0; d < 4; ++d) {
        int rr = row + (d == 0) - (d == 1), cc = col + (d == 2) - (d == 3);
        if (rr < 0 || cc < 0 || rr >= tiles || cc >= tiles)
          continue;
        int other = rr * tiles + cc;
        if (!accepted[other])
          continue;
        // Both ends of the shared edge must agree to within 3 cm.
        bool continuous = true;
        for (int end = 0; end < 2; ++end) {
          double ix, iy;
          if (rr != row) {
            ix = max(row, rr) * kTileCells - .5;
            iy = col * kTileCells - .5 + end * kTileCells;
          } else {
            ix = row * kTileCells - .5 + end * kTileCells;
            iy = max(col, cc) * kTileCells - .5;
          }
          double x = edge_x - ix * res, y = edge_y - iy * res;
          if (fabs(height_at(local[t], x, y) - height_at(local[other], x, y)) >
              .03)
            continuous = false;
        }
        if (continuous) {
          accepted[t] = 1;
          changed = true;
          break;
        }
      }
    }
    if (!changed)
      break;
  }
}
__device__ const PlaneCandidate &ground_for(int key, int n,
                                            const PlaneCandidate *global,
                                            const PlaneCandidate *local,
                                            const int *accepted) {
  int tiles = (n + kTileCells - 1) / kTileCells;
  int t = (key / n / kTileCells) * tiles + key % n / kTileCells;
  if (accepted[t])
    return local[t];
  // A mixed obstacle/ground tile cannot fit its own plane. Extrapolate only
  // from a directly adjacent confirmed tile, so obstacle tops stay above it.
  int row = t / tiles, col = t % tiles, best = -1;
  double distance = 1e30;
  for (int dr = -1; dr <= 1; ++dr)
    for (int dc = -1; dc <= 1; ++dc) {
      int rr = row + dr, cc = col + dc;
      if (rr < 0 || cc < 0 || rr >= tiles || cc >= tiles)
        continue;
      int other = rr * tiles + cc;
      if (!accepted[other])
        continue;
      double dx = key / n - (rr * kTileCells + 4.5),
             dy = key % n - (cc * kTileCells + 4.5);
      double d = dx * dx + dy * dy;
      if (d < distance) {
        distance = d;
        best = other;
      }
    }
  return best >= 0 ? local[best] : *global;
}

__global__ void aggregate(const float3* xyz, const int* keys, int capacity,
                          const PlaneCandidate *plane,
                          const PlaneCandidate *local, const int *accepted,
                          int n, double maximum_height,
                          unsigned long long* winners, int* counters) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= capacity || keys[c] < 0)
    return;
  float z = xyz[c].z;
  if (!isfinite(plane->c) ||
      plane_height(xyz[c], ground_for(keys[c], n, plane, local, accepted)) >
          maximum_height) {
    atomicAdd(counters + 1, 1);
    return;
  }
  unsigned bits = __float_as_uint(z);
  if (z == 0)
    bits = 0;
  unsigned order = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
  atomicMax(winners + keys[c],
            (static_cast<unsigned long long>(order) << 32) | unsigned(c));
  atomicAdd(counters + 2, 1);
}
__global__ void fuse(State *state, const unsigned long long *winner,
                     const float3 *xyz, const PlaneCandidate *plane,
                     const PlaneCandidate *local, const int *accepted,
                     const Pose *pose, float *output, int8_t *occupancy, int n,
                     double res, double minimum_height, int *counters,
                     double* stats) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, cells = n * n;
  if (c >= cells)
    return;
  State s = state[c];
  const Pose& p = *pose;
  if (winner[c]) {
    float z = xyz[unsigned(winner[c])].z;
    float confidence = fminf(1.f, fmaxf(float(p.v[27]), .001f));
    float measurement = .01f / confidence;
    if (isfinite(s.z)) {
      float gain = s.variance / (s.variance + measurement);
      s.z = s.z + gain * (z - s.z);
      s.variance = (1 - gain) * s.variance;
    } else {
      s.z = z;
      s.variance = measurement;
    }
    bool obstacle =
        plane_height(xyz[unsigned(winner[c])],
                     ground_for(c, n, plane, local, accepted)) > minimum_height;
    if (obstacle) {
      s.free = 0;
      s.semantic = fminf(1.f, fmaxf(-1.f, s.semantic + confidence));
    } else {
      s.semantic = fminf(1.f, fmaxf(-1.f, s.semantic - .5f * confidence));
      s.free = fminf(1.f, fmaxf(-1.f, s.free + confidence));
    }
    s.seen = p.v[26];
    s.x = p.v[24] + ((n - 1) / 2.0 - c / n) * res;
    s.y = p.v[25] + ((n - 1) / 2.0 - c % n) * res;
    atomicAdd(counters + (obstacle ? 3 : 4), 1);
  }
  state[c] = s;
  float v[4] = {s.z, s.semantic >= 1 ? 2.f : (s.free >= 1 ? 1.f : NAN),
                s.free >= 1 ? 1.f : NAN, isfinite(s.z) ? 0.f : NAN};
  int wire = (c % n) * n + c / n;
  for (int k = 0; k < 4; ++k) {
    output[k * cells + c] = v[k];
    output[(k + 4) * cells + wire] = v[k];
  }
  int occ = (n - 1 - c % n) * n + (n - 1 - c / n);
  occupancy[occ] = s.semantic >= 1 ? 100 : (s.free >= 1 ? 0 : -1);
}
__global__ void finish_stats(const int* counters, double* stats) {
  if (!threadIdx.x && !blockIdx.x)
    for (int i = 1; i < 5; ++i)
      stats[i + 2] = counters[i];
}
}  // namespace
struct ThresholdMap::Impl {
  int capacity, n;
  double res, minimum, maximum, ttl;
  State *old = nullptr, *next = nullptr;
  Ground* ground = nullptr;
  PlaneCandidate *plane = nullptr, *candidates = nullptr;
  PlaneCandidate *local = nullptr;
  int *accepted = nullptr;
  Pose* pose = nullptr;
  float3* xyz = nullptr;
  float *heights = nullptr, *sorted = nullptr, *output = nullptr;
  int *keys = nullptr, *targets = nullptr, *history_winners = nullptr,
      *counters = nullptr;
  double2* moved_xy = nullptr;
  unsigned long long* winners = nullptr;
  float4* validation_points = nullptr;
  int* validation_count = nullptr;
  double* stats = nullptr;
  int8_t* occupancy = nullptr;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  Pose host_pose{};
  float* host_output = nullptr;
  int8_t* host_occupancy = nullptr;
  double* host_stats = nullptr;
  std::vector<void*> device_allocations;
  template <class T> void allocate(T *&p, size_t count) {
    check(cudaMalloc(&p, count * sizeof(T)));
    device_allocations.push_back(p);
  }
  ~Impl() {
    for (void *p : device_allocations)
      cudaFree(p);
    if (host_output)
      cudaFreeHost(host_output);
    if (host_occupancy)
      cudaFreeHost(host_occupancy);
    if (host_stats)
      cudaFreeHost(host_stats);
  }
};
ThresholdMap::ThresholdMap(int capacity, int side, double resolution,
                           double minimum, double maximum, double ttl)
    : impl_(new Impl) {
  if (capacity < 1 || capacity > 1000000 || side < 1 || side > 512 ||
      !std::isfinite(resolution) || resolution <= 0 ||
      !std::isfinite(minimum) || !std::isfinite(maximum) || minimum < 0 ||
      maximum <= minimum || !std::isfinite(ttl) || ttl <= 0)
    throw std::invalid_argument("Invalid threshold-map configuration");
  auto& r = *impl_;
  r.capacity = capacity;
  r.n = side;
  r.res = resolution;
  r.minimum = minimum;
  r.maximum = maximum;
  r.ttl = ttl;
  int cells = side * side;
  r.allocate(r.old, cells);
  r.allocate(r.next, cells);
  r.allocate(r.ground, 1);
  r.allocate(r.plane, 1);
  r.allocate(r.candidates, kPlaneCandidates);
  r.allocate(r.local, ((side + 9) / 10) * ((side + 9) / 10));
  r.allocate(r.accepted, ((side + 9) / 10) * ((side + 9) / 10));
  r.allocate(r.pose, 1);
  r.allocate(r.xyz, capacity);
  r.allocate(r.heights, capacity);
  r.allocate(r.sorted, capacity);
  r.allocate(r.keys, capacity);
  r.allocate(r.targets, cells);
  r.allocate(r.moved_xy, cells);
  r.allocate(r.history_winners, cells);
  r.allocate(r.winners, cells);
  r.allocate(r.counters, 5);
  r.allocate(r.output, 8 * cells);
  r.allocate(r.occupancy, cells);
  r.allocate(r.stats, 7);
  check(cub::DeviceRadixSort::SortKeys(nullptr, r.scratch_bytes, r.heights,
                                       r.sorted, capacity));
  check(cudaMalloc(&r.scratch, r.scratch_bytes));
  r.device_allocations.push_back(r.scratch);
  r.allocate(r.validation_points, capacity);
  r.allocate(r.validation_count, 1);
  check(cudaMallocHost(&r.host_output, 8 * cells * sizeof(float)));
  check(cudaMallocHost(&r.host_occupancy, cells));
  check(cudaMallocHost(&r.host_stats, 7 * sizeof(double)));
  initialize<<<(cells + 127) / 128, 128>>>(r.old, r.ground, cells);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
}
ThresholdMap::~ThresholdMap() noexcept = default;
void ThresholdMap::set_pose(const std::array<double, 30>& pose) {
  for (double v : pose)
    if (!std::isfinite(v))
      throw std::invalid_argument("Nonfinite threshold-map pose");
  std::memcpy(impl_->host_pose.v, pose.data(), sizeof(Pose));
}
void ThresholdMap::enqueue(const void *points, const int *count,
                           cudaStream_t stream) {
  auto& r = *impl_;
  if (!r.host_pose.v[29])
    return;
  int cells = r.n * r.n;
  check(cudaMemcpyAsync(r.pose, &r.host_pose, sizeof(Pose),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(r.counters, 0, 5 * sizeof(int), stream));
  check(cudaMemsetAsync(r.history_winners, 255, cells * sizeof(int), stream));
  history_targets<<<(cells + 127) / 128, 128, 0, stream>>>(
      r.old, r.targets, r.moved_xy, r.history_winners, r.pose, r.n, r.res);
  history_move<<<(cells + 127) / 128, 128, 0, stream>>>(
      r.old, r.next, r.history_winners, r.moved_xy, r.pose, r.ground, cells,
      r.ttl);
  transform<<<(r.capacity + 127) / 128, 128, 0, stream>>>(
      static_cast<const float4 *>(points), count, r.xyz, r.heights, r.keys,
      r.counters, r.pose, r.capacity, r.n, r.res);
  check(cub::DeviceRadixSort::SortKeys(r.scratch, r.scratch_bytes, r.heights,
                                       r.sorted, r.capacity, 0, 32, stream));
  estimate_ground<<<1, 1, 0, stream>>>(r.sorted, r.counters, r.ground, r.stats);
  plane_candidates<<<kPlaneCandidates, 128, 0, stream>>>(
      r.xyz, r.keys, r.capacity, r.ground, r.candidates);
  select_plane<<<1, 1, 0, stream>>>(r.candidates, r.counters, r.ground,
                                    r.plane);
  refine_plane<<<1, 128, 0, stream>>>(r.xyz, r.keys, r.capacity, r.plane,
                                                r.stats);
  local_planes<<<((r.n + 9) / 10) * ((r.n + 9) / 10), 128, 0, stream>>>(
      r.xyz, r.keys, r.capacity, r.local, r.n);
  connect_local_planes<<<1, 1, 0, stream>>>(r.local, r.plane, r.accepted,
                                            r.pose, r.n, r.res);
  check(cudaMemsetAsync(r.winners, 0, cells * sizeof(unsigned long long),
                        stream));
  aggregate<<<(r.capacity + 127) / 128, 128, 0, stream>>>(
      r.xyz, r.keys, r.capacity, r.plane, r.local, r.accepted, r.n, r.maximum,
      r.winners, r.counters);
  fuse<<<(cells + 127) / 128, 128, 0, stream>>>(
      r.next, r.winners, r.xyz, r.plane, r.local, r.accepted, r.pose, r.output,
      r.occupancy, r.n, r.res, r.minimum, r.counters, r.stats);
  finish_stats<<<1, 1, 0, stream>>>(r.counters, r.stats);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(r.host_output, r.output, 8 * cells * sizeof(float),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(r.host_occupancy, r.occupancy, cells,
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(r.host_stats, r.stats, 7 * sizeof(double),
                        cudaMemcpyDeviceToHost, stream));
  std::swap(r.old, r.next);
}
void ThresholdMap::validate_points(const float* points, int count,
                                   const std::array<double, 30>& pose) {
  auto& r = *impl_;
  if (count < 0 || count > r.capacity || (count && !points))
    throw std::invalid_argument("Invalid validation point count");
  set_pose(pose);
  if (count)
    check(cudaMemcpy(r.validation_points, points, count * sizeof(float4),
                     cudaMemcpyHostToDevice));
  check(cudaMemcpy(r.validation_count, &count, sizeof(int),
                   cudaMemcpyHostToDevice));
  enqueue(r.validation_points, r.validation_count, nullptr);
  check(cudaStreamSynchronize(nullptr));
}
cv::Mat ThresholdMap::snapshot() const {
  auto& r = *impl_;
  return cv::Mat(8 * r.n, r.n, CV_32F, r.host_output).clone();
}
cv::Mat ThresholdMap::occupancy() const {
  auto& r = *impl_;
  cv::Mat out;
  cv::Mat(1, r.n * r.n, CV_8S, r.host_occupancy).convertTo(out, CV_32F);
  return out;
}
cv::Mat ThresholdMap::statistics() const {
  cv::Mat out;
  cv::Mat(1, 7, CV_64F, impl_->host_stats).convertTo(out, CV_32F);
  return out;
}
}  // namespace ffstereo
