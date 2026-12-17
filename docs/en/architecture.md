# open_perception Architecture

[简体中文](../cn/architecture.md) · [Interfaces](interfaces.md) · [Usage examples](usage-examples.md)

## Contents

1. [Operating modes](#1-operating-modes)
2. [Runtime sequence](#2-runtime-sequence)
3. [Timeouts and fallback behavior](#3-timeouts-and-fallback-behavior)

## 1. Operating modes

| Mode | Launch arguments | Data path |
| --- | --- | --- |
| Stereo only | `enable_mapping:=false enable_semantics:=false` | Rectified stereo images, depth, and camera intrinsics. This mode skips the input readiness check and can run without localization. |
| Full perception (default) | Both arguments set to `true` | Stereo outputs, CUDA geometry maps, YOLO segmentation images, and depth-based person markers. |

Mapping and semantics can be enabled independently. Enabling either starts `wait_for_inputs`. YOLO starts after the check succeeds if semantics are enabled. In either mode, use `stereo_model` to select FFS (default) or LAS2-H, and `publish_points:=true` to enable the colored point cloud. [Launch arguments](usage-examples.md#5-launch-arguments)

## 2. Runtime sequence

Read time from top to bottom. From left to right, the columns show the launch entry point, upstream inputs, perception nodes, and downstream subscribers. The cameras deliver frames independently, and the stereo node pairs them to produce depth. YOLO can start processing rectified images before depth is available. The arrival order of map and stereo messages depends on process scheduling.

```mermaid
sequenceDiagram
    participant Launch as Launch entry point
    box Upstream inputs
        participant L as Left camera
        participant R as Right camera
        participant TF as Upstream TF
    end
    box Perception nodes and processes
        participant S as Stereo node<br/>stereo_node
        participant Ready as Readiness check<br/>wait_for_inputs
        participant T as Map TF process
        participant M as Map publisher process
        participant Y as YOLO segmentation node<br/>yolo_seg_node
    end
    participant D as Downstream ROS 2 subscribers

    Note over L,D: Initialization
    Launch->>S: Start the stereo node, load calibration, and broadcast static camera TF
    opt Mapping enabled
        S->>T: Start the TF receiver process
        S->>M: Start the map publisher process
    end
    opt Mapping or semantics enabled, independently of stereo startup
        Launch->>Ready: Subscribe to rectified images, CameraInfo, and TF
    end
    S->>L: Connect to the left camera Unix socket
    S->>R: Connect to the right camera Unix socket

    Note over L,D: Input readiness
    L-->>S: Left NV12 DMA-BUF and capture timestamp
    R-->>S: Right NV12 DMA-BUF and capture timestamp
    S->>S: Wait for the first valid frame pair, then load the selected TensorRT engine
    S->>S: Take subsequent frame pairs and start GPU processing and stereo output
    opt Readiness check started
        S-->>Ready: Rectified images, CameraInfo, and static camera TF
        TF-->>Ready: Localization and camera mount TF
        break Inputs unavailable within 60 seconds
            Ready-->>Launch: Exit with a nonzero status and trigger launch shutdown
        end
        Ready-->>Launch: Images, intrinsics, and TF ready, exit status 0
        opt Semantics enabled
            Launch->>Y: Start YOLO, load the model, and subscribe to stereo outputs
        end
    end

    Note over L,D: Continuous processing and publishing
    loop Subsequent frames
        L-->>S: Left frame
        R-->>S: Right frame
        S->>S: Pair frames by capture timestamp with a default tolerance of 1 ms
        opt Mapping enabled
            TF-->>T: Localization and camera mount TF
            S-->>T: Static camera TF
            T-->>S: Provide the latest pose snapshot through a shared slot
            S->>S: Check whether this frame can update the map
        end
        S->>S: Rectify and crop on the GPU
        S-->>D: Rectified images and CameraInfo
        opt YOLO running
            S-->>Y: Early rectified images and available intrinsics
        end
        par Stereo inference and geometric mapping
            S->>S: Run stereo inference and compute depth and a sparse point cloud
            opt Mapping enabled and pose valid for this frame
                S->>S: Update CUDA maps using depth and ground height thresholds
                S-->>M: Write the latest map snapshot and notify the publisher process
            end
            par Stereo outputs
                S-->>D: Depth
                opt Colored point cloud enabled
                    S-->>D: points
                end
                opt YOLO running
                    S-->>Y: Cache depth by capture timestamp
                end
            and Independent map publishing
                opt Map snapshot available to publish
                    M-->>D: grid_map and occupancy_grid, each published only when subscribed
                end
            end
        and YOLO semantic processing
            opt YOLO running
                Y->>Y: Segment and track using the rectified image
                Y->>Y: Wait for matching depth (0.5 seconds by default)
                alt Matching depth arrives
                    Y-->>D: yolo_seg_image if enabled and subscribed
                    Y-->>D: person_markers if subscribed and projection TF is available
                else Wait times out
                    Y->>Y: Drop this frame and continue processing subsequent frames
                end
            end
        end
    end

    Note over L,D: Shutdown
    Launch->>S: Ctrl+C or launch shutdown
    S->>S: Disconnect both cameras, stop worker threads, and join them
    opt Map processes started
        S->>T: Close the parent-monitoring pipe and reap the process
        S->>M: Close the parent-monitoring pipe and reap the process
    end
    opt YOLO started
        Launch->>Y: Request shutdown, wake waiting threads, and join workers
    end
```

## 3. Timeouts and fallback behavior

- **Stereo input.** Left and right frames arrive independently and are paired in bounded queues. The default frame-pair timeout is 10 seconds both before engine loading and during processing. A timeout exits the stereo node and shuts down the launch. Images and depth use the same left-camera capture timestamp. [Stereo node](../../live/stereo_node.py)
- **Startup check.** A rectified image must have arrived within the last second, the CameraInfo frame ID must match the image frame ID, and the `fixed_frame → open_perception_left_rect_optical_frame`, `base_link`, and world-to-`fixed_frame` transforms must be available (`map → base_link` with closed-source localization, `camera_init → body_zup` with open-source localization). This check runs alongside the stereo node and validates images, intrinsics, and TF. [Readiness check](../../src/open_perception_bringup/scripts/wait_for_inputs)
- **Map pose.** Mapping reads the latest TF from a shared slot and uses the transform from the camera to `fixed_frame`. If the pose snapshot is missing or stale, or the camera transform is unavailable, mapping skips that frame and stereo depth continues. The readiness check only confirms that the TF can be looked up; history fusion also requires the world-to-`fixed_frame` transform to be recent and upright. Closed-source localization must keep `map → base_link` yaw-only; `camera_init → body_zup` from open-source localization satisfies this by construction. If it is not upright, mapping can still produce a map for the current frame but resets the history, so map output alone does not prove localization is healthy. The publisher process can skip overwritten or stale snapshots. [Map IPC](../../live/threshold_map_ipc.py) · [Map pose handling](../../live/threshold_map.py)
- **Semantic outputs.** YOLO uses depth with the same timestamp as the current segmentation result. Person markers also require valid depth and projection TF. This launch disables YOLO's built-in geometry mapping. CUDA mapping runs independently of semantic outputs. [YOLO node](../../src/open_perception_bringup/open_perception/yolo_seg_node.py)
