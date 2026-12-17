#!/usr/bin/env bash
# Build the perception workspace. Run inside the container.
set -euo pipefail

HOST_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$HOST_ROOT"

if ! command -v colcon >/dev/null 2>&1; then
    echo "Run this inside the container:" >&2
    echo "  bash container/run.sh && podman exec -it open-perception bash" >&2
    exit 1
fi

JOBS="${JOBS:-4}"
export MAKEFLAGS="-j${JOBS}"
export CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}"

# The mounted ROS CMake configs record absolute NumPy include paths. Report the
# exact missing path here instead of failing later during CMake generation.
missing_numpy=()
while IFS= read -r numpy_include; do
    if [ ! -d "$numpy_include" ]; then
        missing_numpy+=("$numpy_include")
    fi
done < <(
    { grep -rhoE '/[^ "]*numpy[^ "]*include' /opt/ros/humble/share/*/cmake/*.cmake 2>/dev/null || true; } | sort -u
)
if [ ${#missing_numpy[@]} -gt 0 ]; then
    echo "Missing NumPy include directories referenced by ROS CMake configs:" >&2
    printf '  %s\n' "${missing_numpy[@]}" >&2
    echo "Provide them on the host, then recreate the container with container/run.sh." >&2
    exit 1
fi

# ROS setup scripts reference unset variables; relax nounset while sourcing.
set +u
source /opt/ros/humble/setup.bash
set -u

colcon build \
    --packages-up-to open_perception_bringup \
    --parallel-workers 2 \
    --cmake-args -DCMAKE_BUILD_TYPE=Release \
                 -DOpenCV_DIR=/usr/local/lib/cmake/opencv4

set +u
source install/setup.bash
set -u

echo "Done."
