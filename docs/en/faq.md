# open_perception FAQ

## Contents

1. [Image build fails at the cache mount](#1-image-build-fails-at-the-cache-mount)
2. [Container or ROS setup fails](#2-container-or-ros-setup-fails)
3. [The launch waits for inputs or output is missing](#3-the-launch-waits-for-inputs-or-output-is-missing)
4. [The pipeline stops during startup or processing](#4-the-pipeline-stops-during-startup-or-processing)

## 1. Image build fails at the cache mount

A rootless Podman setup with an older `runc` can reject the `RUN --mount=type=cache` step with this error.

```text
runc create failed: invalid mount ... bind mounts cannot have any filesystem-specific options applied
```

Retry from the repository root on the PC2 host as `agi`. The environment variable applies to this build and completed image layers can be reused. [Cache mount in the Containerfile](../../container/Containerfile)

```bash
BUILDAH_ISOLATION=chroot bash container/build_image.sh
```

## 2. Container or ROS setup fails

| Symptom | First check |
| --- | --- |
| The image build cannot find its parent image | Confirm `localhost/agi/aimdk-dev:dev` exists in the `agi` user's Podman image store. |
| The container reports a missing dependency | Check the path in `Missing readable dependency`. Standard mounts include the robot DDS profile at `/home/agi/.aima/env/super_client.xml`, CUDA, ROS Humble, and TensorRT. |
| ROS cannot find `open_perception_bringup` | Confirm `bash container/build.sh` completed. From the workspace root in the current container shell, run `source /opt/ros/humble/setup.bash` and `source install/setup.bash`. |
| The workspace cannot find `grid_map_msgs` | Check that the mounted `/opt/ros/humble` contains `grid_map_msgs` from the matching robot environment. |
| TensorRT cannot load an engine | Check the platform and TensorRT version against the bundled engine target. Use an engine built for your target. |

## 3. The launch waits for inputs or output is missing

1. If rectified images and CameraInfo are missing, verify both front stereo camera streams are enabled. Check that the container can see the HAL sockets in `/tmp`. Check the calibration path, the camera buffer dimensions, and the ROI. The readiness check times out after 60 seconds. [Readiness check](../../src/open_perception_bringup/scripts/wait_for_inputs)
2. If depth is present and the full launch still waits, check DDS configuration, built-in localization, and camera mounting TF from another prepared container shell. Each command below runs continuously. Stop it with **Ctrl+C**.

   ```bash
   # Closed-source localization
   ros2 run tf2_ros tf2_echo map base_link
   ros2 run tf2_ros tf2_echo base_link open_perception_left_rect_optical_frame

   # Open-source localization (fixed_frame:=body_zup)
   ros2 run tf2_ros tf2_echo camera_init body_zup
   ros2 run tf2_ros tf2_echo body_zup stereo_head_front
   ```

3. If output is missing in a viewer, confirm the corresponding launch option and topic. Match the publisher QoS, including best-effort for maps and reliable, transient-local for CameraInfo. A person marker requires a detection with valid depth. Color point clouds require `publish_points:=true`. [ROS topics and modes](interfaces.md#3-output-interfaces)

## 4. The pipeline stops during startup or processing

Check the ROS launch output and the memory guard's `live_guard_*.jsonl` logs. The ROS entry point places guard logs in `~/.ros/log/open_perception/` by default, or in `open_perception/` under `ROS_LOG_DIR` if set. `FFS_LOG_DIR` overrides that guard directory. [ROS stereo entry point](../../src/open_perception_bringup/scripts/stereo_node)

The guard requires at least 3.5 GiB of available host memory at startup. It stops the supervised stereo process below 1.5 GiB during processing. Use `free -h` to check the available host memory before retrying. The launch shuts down if the stereo process exits or the input readiness check fails. [Memory guard](../../tools/process_guard.py) · [Launch shutdown handlers](../../src/open_perception_bringup/launch/perception.launch.py)

`/open_perception/diagnostics` reports capture, stereo pairing, and stage timings. `/open_perception/grid_diagnostics` reports mapping timings and counts of superseded or expired map results. Inspect them with `ros2 topic echo` from a prepared container shell. Stop the launch with **Ctrl+C** before starting another instance.
