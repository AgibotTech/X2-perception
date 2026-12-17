#!/usr/bin/env bash
# Create the rootless perception development container. Run as the agi user.
set -euo pipefail

IMAGE=${IMAGE:-localhost/agi/open-perception:640x288}
NAME=${NAME:-open-perception}
HOST_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
APP_ROOT=$HOST_ROOT

test "$(id -un)" = agi
# Recreate the container so the current mount list always takes effect.
if podman container exists "$NAME"; then
    echo "Removing existing container: $NAME"
    podman rm -f "$NAME" >/dev/null
fi

MOUNTS=()
add_mount() {
    if [ -e "$1" ]; then
        MOUNTS+=(-v "$1:$2:${3:-ro}")
    fi
}

# Fail early when the standard robot environment is missing a required mount.
for required in \
    "$HOST_ROOT" \
    /home/agi/.aima/env/super_client.xml \
    /usr/local/cuda \
    /opt/ros/humble \
    /usr/lib/python3.10/dist-packages/tensorrt; do
    test -r "$required" || {
        echo "Missing readable dependency: $required" >&2
        exit 1
    }
done

# The mounted ROS CMake configs record absolute NumPy include paths that differ
# between robots. Mount each path this host provides; build.sh reports any that
# are still missing inside the container.
while IFS= read -r numpy_include; do
    if [ -d "$numpy_include" ]; then
        add_mount "$numpy_include" "$numpy_include" ro
    fi
done < <(
    { grep -rhoE '/[^ "]*numpy[^ "]*include' /opt/ros/humble/share/*/cmake/*.cmake 2>/dev/null || true; } | sort -u
)

# Keep the same source path inside and outside the container for colcon builds.
add_mount "$HOST_ROOT" "$APP_ROOT" rw
add_mount /home/agi/.aima/env/super_client.xml /robot/software/entry/cfg/super_client.xml ro
add_mount /tmp /tmp rw
add_mount /opt/ros /opt/ros ro
add_mount /usr/local/cuda /usr/local/cuda ro
add_mount /usr/src/jetson_multimedia_api /usr/src/jetson_multimedia_api ro
add_mount /usr/lib/aarch64-linux-gnu/tegra /usr/lib/aarch64-linux-gnu/tegra ro
add_mount /usr/lib/aarch64-linux-gnu /host-libs/aarch64-linux-gnu ro
add_mount /usr/lib/python3.10/dist-packages/tensorrt /usr/lib/python3/dist-packages/tensorrt ro
add_mount /dev /dev rslave

for file in \
    /usr/lib/aarch64-linux-gnu/libcudnn*.so* \
    /usr/lib/aarch64-linux-gnu/libnvinfer*.so* \
    /usr/lib/aarch64-linux-gnu/libnvonnxparser*.so* \
    /usr/lib/aarch64-linux-gnu/libcublas*.so* \
    /usr/lib/aarch64-linux-gnu/libcufft*.so* \
    /usr/lib/aarch64-linux-gnu/libcurand*.so* \
    /usr/lib/aarch64-linux-gnu/libcusolver*.so* \
    /usr/lib/aarch64-linux-gnu/libcusparse*.so* \
    /usr/lib/aarch64-linux-gnu/libnvrtc*.so*; do
    add_mount "$file" "$file" ro
done

# TensorRT headers are needed to build the native library in the container.
for file in /usr/include/aarch64-linux-gnu/Nv*.h /usr/include/Nv*.h; do
    add_mount "$file" "$file" ro
done

# Translate standard robot device groups into rootless container GIDs.
GROUPS_ARGS=()
GID_MAP=$(podman info --format '{{.Host.IDMappings.GIDMap}}')
for host_gid in 20 29 44 106 109 995 1000; do
    container_gid=$(
        printf '%s\n' "$GID_MAP" |
            grep -oE '\{[0-9]+ '"$host_gid"' [0-9]+\}' |
            head -1 |
            grep -oE '^\{[0-9]+' |
            tr -d '{' || true
    )
    if [ -n "$container_gid" ]; then
        GROUPS_ARGS+=(--group-add "$container_gid")
    fi
done

podman run -d --name "$NAME" \
    --label org.agibot.module=open_perception \
    --ipc=host --network=host --pid=host --device nvidia.com/gpu=all \
    --memory="${MEMORY_LIMIT:-8g}" --memory-swap="${MEMORY_LIMIT:-8g}" --pids-limit=1024 \
    "${GROUPS_ARGS[@]}" "${MOUNTS[@]}" \
    -e HOME=/home/agi \
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/robot/software/entry/cfg/super_client.xml \
    -e PATH=/opt/ros/humble/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/opt/ros/humble/lib:/host-libs/aarch64-linux-gnu:/host-libs/aarch64-linux-gnu/openblas-pthread \
    -w "$APP_ROOT" "$IMAGE"
