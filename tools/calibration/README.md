# Stereo camera calibration

**English** | [简体中文](README-cn.md) | [Module home](../../README.md)

Capture synchronized raw stereo grayscale images, estimate left and right intrinsics K, distortion D, and stereo extrinsics R/T with the OpenCV fisheye model, and write a robot-local `stereo_calibration.json`.

## Environment and preparation

Run this inside the perception development container on the robot with the repository root as the working directory. See the [perception guide](../../README.md) for container setup. The tool uses NumPy, OpenCV, and the camera DMA-BUF socket, and does not depend on ROS nodes or GPU inference.

- The camera HAL must deliver raw, unrectified images. Stop perception during calibration to reduce resource contention.
- Prepare a flat checkerboard and **measure the edge length of one black or white square**, excluding the outer white border.
- `--corners` takes the number of inner corners in columns and rows. For example, 6×5 squares correspond to `--corners 5 4`. Use a rectangular inner-corner grid with different column and row counts; square grids cannot be disambiguated for a 90° rotation.

## Capture and calibrate

The example uses 5×4 inner corners, a measured 45 mm square, and a 120 s capture:

```bash
bash tools/calibration/run.sh \
  --corners 5 4 --board-mm 45 --seconds 120 \
  --output "$PWD/tools/calibration/capture_$(date +%Y%m%d_%H%M%S)"
```

`--output` must be a directory that does not exist yet. By default the tool takes a 2048×1536 ROI at `(8, 8)` in the camera buffer; change it with `--roi X Y WIDTH HEIGHT`. Pairs are matched by left and right timestamps with at most 2 ms difference, saving one pair about every 0.5 s; at least 40 complete pairs are required.

A live preview window (`stereo calibration`) opens when capture starts: the left half shows the left eye, the right half the right eye, a green line separates them, and the top-left corner shows
`pairs=<captured pairs>  <seconds left>  q = stop` so you can confirm the board is fully visible in both views. Press `q` or `Esc` in the window to abort (an aborted capture counts as incomplete and is not used for fitting).

- The window opens on the current display (`DISPLAY`). Robots usually have no local desktop, so run `ssh -X agi@<robot IP>` first; when running inside the container, pass the host `DISPLAY`, `/tmp/.X11-unix`, and `~/.Xauthority` into it.
- Without `DISPLAY`, or when the window cannot open (missing GTK and so on), the tool prints one line and capture continues normally.
- `--no-preview` disables the window; `--preview-scale` sets the window width (default 1280); `--preview-hz` sets the refresh rate (default 10; use 2–4 on a slow `ssh -X` link).

Move the board across the center, edges, and different distances, and vary the tilt. The board must be fully visible in both views. The tool requires at least 28 valid corner pairs (at least 20 for training and 8 held out), 4 distinct poses, and enough position and scale coverage; holding the same pose repeatedly can cause the fit to be rejected.

By default the tool reads the head left and right camera sockets and their frame IDs. Other capture interfaces can use `--left-socket`, `--right-socket`, `--left-frame`, and `--right-frame`. The default physical baseline check range is 0.05–0.08 m; other cameras should set the measured range with `--baseline-range-m MIN MAX`.

### Calibration approach

The tool first checks the geometric continuity of the corner grid, then groups poses by board position and scale and fixes the training and held-out sets. Training images estimate the left and right intrinsics and determine the right-eye corner orientation from a consistent stereo transform across poses; images with ambiguous orientation are discarded. A joint stereo optimization follows, and the held-out images evaluate error without participating in fitting. If no consistent extrinsics can be determined, check the corners and the left/right camera order, and add board images at more distances and tilts.

## Output and usage

`--output` selects the capture directory. When capture ends, the script runs calibration and saves parameters and the evaluation report under `results/` in that directory.

```text
capture_YYYYMMDD_HHMMSS/
├── summary.json                   ROI, board, and completion status
├── stereo_pair_manifest.jsonl     Left/right image paths and timestamps
├── *_left.png / *_right.png       Raw ROI grayscale images
├── detected_corners_raw.npz       Corners and train/held-out indices before initial fitting
├── detected_corners.npz           Valid corners and train/held-out indices
├── fit_diagnostics.json           Parameter estimation and fit errors
└── results/
    ├── stereo_calibration.json   Robot-local calibration used by perception
    ├── joint_new_KD_RT.json      Jointly optimized intrinsics and extrinsics
    ├── fixed_mono_KD_refit_RT.json Stereo result with fixed monocular intrinsics
    └── report.json               Data filtering, pose grouping, and held-out error
```

Review the initialization method, reprojection error, epipolar error, and fitted baseline in `report.json`, and check the actual depth scale and left/right rectification. Generated files do not guarantee accuracy; a held-out evaluation from the same capture does not replace independent data validation. The tool never overwrites the active calibration and never modifies the camera-to-body mounting TF.

### Calibration file format

`results/stereo_calibration.json` uses the OpenCV fisheye model; see the [bundled example](../../src/open_perception_bringup/config/stereo_calibration.json) for the field layout:

| Field | Meaning |
|---|---|
| `model` | `opencv_fisheye` |
| `image_size` | `[width, height]` of the calibration image in pixels |
| `left`, `right` | 3×3 intrinsic matrix `K` and four distortion coefficients `D` per camera |
| `R`, `T` | Rotation matrix and translation vector from left to right camera, `T` in meters |
| `baseline_m` | Length of the translation vector `T` in meters |
| `convention` | `right_xyz=R@left_xyz+T; T meters` |

Calibration must match the crop and resize of the actual input images. Perception uses a 2048×1536 ROI; for a 2064×1552 buffer the default ROI starts at `(8, 8)`, and the launch arguments `roi_x` and `roi_y` must match the capture configuration. When converting intrinsics from the full buffer to the ROI, subtract the ROI top-left offset from the `K` principal point.

### Configure perception

Replace `capture_YYYYMMDD_HHMMSS` below with the capture directory just generated and launch in the perception workspace:

```bash
ros2 launch open_perception_bringup perception.launch.py \
  calibration:="$PWD/tools/calibration/capture_YYYYMMDD_HHMMSS/results/stereo_calibration.json"
```

You can also save the robot-local calibration to `src/open_perception_bringup/config/stereo_calibration.json`, rebuild, and source the workspace to use it as the default. colcon installs that file to `share/open_perception_bringup/config/`. The bundled file is for format reference only and must be replaced with measured parameters before use.

After changing the default calibration file, rebuild and source the workspace; with an external file, update it and restart perception. Stereo `R/T` describes the relative relationship between the two cameras, and the camera-to-body mounting TF must be configured separately.

Capturing and fitting at another image size requires matching adaptation of the perception input.
