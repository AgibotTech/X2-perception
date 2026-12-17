"""Command-line options for the fixed-size FFS point-cloud runtime.

Legacy CPU options remain parseable for compatibility. The live entry point
validates that the selected options match the deployed 640x288 GPU path.
"""

import argparse
from pathlib import Path


def build_parser(geometry, preprocessing, description):
    argument_parser = argparse.ArgumentParser(description=description)
    argument_parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    argument_parser.add_argument("--stereo-model", choices=("ffs", "las"), default="ffs")
    # ROS entry supplies the installed config path; direct use falls back to the source workspace.
    base = Path(__file__).resolve().parents[1] / "src/open_perception_bringup/config"
    argument_parser.add_argument(
        "--calibration", type=Path, default=base / "stereo_calibration.json"
    )
    argument_parser.add_argument("--calibration-report", type=Path, default=None)
    argument_parser.add_argument(
        "--camera-source",
        type=Path,
        default=Path(__file__).with_name("camera") / "stereo_capture.py",
    )
    argument_parser.add_argument(
        "--camera-roi", type=int, nargs=2, default=(8, 8), metavar=("X", "Y")
    )
    argument_parser.add_argument("--preflight-only", action="store_true")
    argument_parser.add_argument(
        "--gpu-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="NV12 to cloud on CUDA (default)",
    )
    argument_parser.add_argument(
        "--native-depth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="filter depth and generate clouds on the model grid; required "
        "by the deployed GPU path",
    )
    argument_parser.add_argument("--point-stride", type=int, default=4)
    argument_parser.add_argument("--pair-tolerance-ms", type=float, default=1.0)
    argument_parser.add_argument("--eye-queue", type=int, default=2)
    argument_parser.add_argument("--max-pair-age", type=float, default=0.5)
    argument_parser.add_argument("--max-frame-bytes", type=int, default=8 * 1024 * 1024)
    argument_parser.add_argument("--input-timeout", type=float, default=10.0)
    argument_parser.add_argument("--shutdown-timeout", type=float, default=10.0)
    argument_parser.add_argument(
        "--preview-mode",
        choices=("none", "left", "raw-stereo", "input-stereo", "all"),
        default="none",
        help="640x480 display streams; default none (point-cloud preview only); "
        "independent of cloud geometry",
    )
    argument_parser.add_argument("--raw-hz", type=float, default=2.0)
    argument_parser.add_argument("--jpeg-quality", type=int, default=85)
    argument_parser.add_argument(
        "--temporal-prefilter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="default OFF; optional: flow-aligned blend with the previous original "
        "frame (see stereo_preprocess); "
        "--no-temporal-prefilter restores the unblended input",
    )
    argument_parser.add_argument(
        "--prefilter-max-gap-ms",
        type=float,
        default=100.0,
        help="previous frame older than this is not used (live processes " "only the latest pair)",
    )
    argument_parser.add_argument(
        "--depth-edge-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="default ON: invalidate flying pixels at depth discontinuities (see "
        "stereo_preprocess.depth_edge_filter)",
    )
    argument_parser.add_argument(
        "--depth-edge-k", type=int, default=3, choices=preprocessing.EDGE_KERNELS
    )
    argument_parser.add_argument(
        "--depth-edge-tau",
        type=float,
        default=0.05,
        help="relative depth span in the window that flags a pixel (0<tau<=0.5)",
    )
    argument_parser.add_argument(
        "--depth-edge-isolated-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="default ON with --depth-edge-filter: remove only flagged pixels that are"
        " ALSO isolated on the stride-4 "
        "grid (gentler variant, keeps legitimate edge-surface pixels)",
    )
    argument_parser.add_argument(
        "--depth-near",
        type=float,
        default=0.2,
        help="near clip of the published depth/cloud, metres",
    )
    argument_parser.add_argument(
        "--depth-far",
        type=float,
        default=10.0,
        help="far clip of the published depth/cloud in metres (default: 10)",
    )
    argument_parser.add_argument(
        "--input-scale",
        type=float,
        default=0.625,
        help="scale 1024x768 rectified geometry to logical 640x480 before the top crop; "
        "the deployed GPU path requires 0.625 and outputs 640x288 "
        "without disparity upscaling",
    )
    argument_parser.add_argument(
        "--gridmap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="publish nav_msgs/OccupancyGrid built from the same stride-sampled cloud",
    )
    argument_parser.add_argument(
        "--elevation-map",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="publish GridMap elevation and height_above_ground; requires "
        "gridmap and ground filter",
    )
    argument_parser.add_argument(
        "--tf-anchor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="default ON: publish %s -> %s (identity) so this tree connects "
        "to the production one and "
        "base_link lookups / Foxglove resolve. Read-only: no production"
        " frame is modified" % (geometry.ANCHOR_FRAME, geometry.RAW_FRAMES["left"]),
    )
    argument_parser.add_argument(
        "--cv2-threads",
        type=int,
        default=4,
        help="OpenCV CPU pool size for setup and optional image operations "
        "(0..8; 0 uses the default)",
    )
    argument_parser.add_argument(
        "--gridmap-resolution",
        type=float,
        default=0.1,
        help="metres per cell (0.1 => 100x60 cells for the default extents)",
    )
    argument_parser.add_argument(
        "--gridmap-x-min",
        type=float,
        default=0.0,
        help="grid near edge, forward metres in the grid frame",
    )
    argument_parser.add_argument("--gridmap-x-max", type=float, default=10.0)
    argument_parser.add_argument(
        "--gridmap-y-min",
        type=float,
        default=-3.0,
        help="grid right edge (negative: left) in the grid frame",
    )
    argument_parser.add_argument("--gridmap-y-max", type=float, default=3.0)
    argument_parser.add_argument(
        "--gridmap-z-min",
        type=float,
        default=-0.5,
        help="height band kept from the cloud, metres above the camera",
    )
    argument_parser.add_argument("--gridmap-z-max", type=float, default=1.5)
    argument_parser.add_argument(
        "--grid-ground-filter", action=argparse.BooleanOptionalAction, default=False
    )
    argument_parser.add_argument("--grid-ground-frame", default="map")
    argument_parser.add_argument("--grid-obstacle-min-height", type=float, default=0.10)
    argument_parser.add_argument("--grid-obstacle-max-height", type=float, default=1.6)
    argument_parser.add_argument("--grid-ground-window", type=int, default=5)
    argument_parser.add_argument(
        "--fusion-inputs", action=argparse.BooleanOptionalAction, default=True
    )
    argument_parser.add_argument(
        "--parallel-fusion-inputs", action=argparse.BooleanOptionalAction, default=True
    )
    argument_parser.add_argument(
        "--publish-points", action=argparse.BooleanOptionalAction, default=False
    )
    argument_parser.add_argument(
        "--cuda-threshold-map", action=argparse.BooleanOptionalAction, default=True
    )
    argument_parser.add_argument(
        "--cuda-map-ipc", action=argparse.BooleanOptionalAction, default=True
    )
    argument_parser.add_argument("--cuda-map-frame", default="base_link")
    return argument_parser
