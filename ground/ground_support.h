#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

// Additional trial policy, not an upstream Patchwork++ algorithm change.
// A locally flat table is not certified as ground unless connected to nearby
// ground-height support. Unsupported candidates become UNKNOWN, never free.
inline void requireGroundSupport(const Eigen::MatrixXf& cloud, double sensor_height,
                                 std::vector<int8_t>& labels) {
  constexpr int side = 204;
  constexpr double resolution = .10;
  constexpr int offset = side / 2;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> height(side * side, nan);
  std::vector<uint8_t> accepted(side * side, 0);
  std::unordered_map<int, std::vector<int>> cells;
  for (int i = 0; i < cloud.rows(); ++i) {
    if (labels[i] != 0)
      continue;
    int x = static_cast<int>(std::floor(cloud(i, 0) / resolution)) + offset;
    int y = static_cast<int>(std::floor(cloud(i, 1) / resolution)) + offset;
    if (x < 0 || y < 0 || x >= side || y >= side) {
      labels[i] = -1;
      continue;
    }
    cells[x * side + y].push_back(i);
  }
  int seed = -1;
  double seed_distance = std::numeric_limits<double>::infinity();
  for (auto& [key, indices] : cells) {
    std::vector<float> z;
    z.reserve(indices.size());
    for (int i : indices)
      z.push_back(cloud(i, 2));
    const auto index = static_cast<size_t>(std::floor((z.size() - 1) * .2));
    std::nth_element(z.begin(), z.begin() + index, z.end());
    height[key] = z[index];
    double x = (key / side - offset + .5) * resolution;
    double y = (key % side - offset + .5) * resolution;
    double distance = std::hypot(x, y);
    if (distance <= 2. && std::abs(height[key] + sensor_height) <= .15 &&
        distance < seed_distance) {
      seed = key;
      seed_distance = distance;
    }
  }
  std::queue<int> pending;
  if (seed >= 0) {
    pending.push(seed);
    accepted[seed] = 1;
  }
  while (!pending.empty()) {
    int key = pending.front();
    pending.pop();
    int x = key / side, y = key % side;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        if (dx == 0 && dy == 0)
          continue;
        int nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= side || ny >= side)
          continue;
        int next = nx * side + ny;
        // 35-degree local gradient plus 2 cm noise allowance. This is a
        // connectivity test, not a validated robot traversability threshold.
        double allowed = .02 + resolution * std::tan(35. * M_PI / 180.) * std::hypot(dx, dy);
        if (!accepted[next] && std::isfinite(height[next]) &&
            std::abs(height[next] - height[key]) <= allowed) {
          accepted[next] = 1;
          pending.push(next);
        }
      }
    }
  }
  for (const auto& [key, indices] : cells) {
    for (int i : indices) {
      if (!accepted[key] || std::abs(cloud(i, 2) - height[key]) > .08)
        labels[i] = -1;
    }
  }
}
