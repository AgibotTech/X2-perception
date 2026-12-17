"""Launch stereo depth, semantic segmentation and local maps."""

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("open_perception_bringup"))
    stereo = Node(
        package="open_perception_bringup",
        executable="stereo_node",
        output="screen",
        arguments=[
            "--stereo-model",
            LaunchConfiguration("stereo_model"),
            "--pair-tolerance-ms",
            LaunchConfiguration("pair_tolerance_ms"),
            "--camera-roi",
            LaunchConfiguration("roi_x"),
            LaunchConfiguration("roi_y"),
            "--calibration",
            LaunchConfiguration("calibration"),
            "--fusion-inputs",
            PythonExpression(
                [
                    "'--cuda-map-ipc' if '",
                    LaunchConfiguration("enable_mapping"),
                    "'.lower() == 'true' else '--no-cuda-map-ipc'",
                ]
            ),
            "--cuda-map-frame",
            LaunchConfiguration("fixed_frame"),
            PythonExpression(
                [
                    "'--cuda-threshold-map' if '",
                    LaunchConfiguration("enable_mapping"),
                    "'.lower() == 'true' else '--no-cuda-threshold-map'",
                ]
            ),
            PythonExpression(
                [
                    "'--publish-points' if '",
                    LaunchConfiguration("publish_points"),
                    "'.lower() == 'true' else '--no-publish-points'",
                ]
            ),
        ],
        sigterm_timeout="8",
        sigkill_timeout="12",
    )
    semantic = Node(
        package="open_perception_bringup",
        executable="yolo_seg_node",
        output="screen",
        condition=IfCondition(LaunchConfiguration("enable_semantics")),
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "fixed_frame": LaunchConfiguration("fixed_frame"),
                "model_path": LaunchConfiguration("yolo_model"),
                "geometry_mapping_enabled": False,
                "publish_grid_map": False,
                "publish_semantic_points": False,
                "publish_tracked_obstacles": False,
                "publish_obstacle_markers": False,
                "publish_mask_diagnostic": False,
            },
        ],
        sigterm_timeout="8",
        sigkill_timeout="12",
    )
    ready = Node(
        package="open_perception_bringup",
        executable="wait_for_inputs",
        output="screen",
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    LaunchConfiguration("enable_mapping"),
                    "'.lower() == 'true' or '",
                    LaunchConfiguration("enable_semantics"),
                    "'.lower() == 'true'",
                ]
            )
        ),
        parameters=[{"fixed_frame": LaunchConfiguration("fixed_frame")}],
    )

    def inputs_ready(event, context):
        if event.returncode == 0:
            return [semantic]
        return [EmitEvent(event=Shutdown(reason="Perception input readiness failed"))]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "calibration", default_value=str(share / "config/stereo_calibration.json")
            ),
            DeclareLaunchArgument(
                "params_file", default_value=str(share / "config/perception.yaml")
            ),
            DeclareLaunchArgument("stereo_model", default_value="ffs", choices=["ffs", "las"]),
            DeclareLaunchArgument(
                "fixed_frame",
                default_value="base_link",
                choices=["base_link", "body_zup"],
            ),
            DeclareLaunchArgument(
                "yolo_model", default_value=str(share / "models/yolo26n-seg.engine")
            ),
            DeclareLaunchArgument("pair_tolerance_ms", default_value="1.0"),
            DeclareLaunchArgument("roi_x", default_value="8"),
            DeclareLaunchArgument("roi_y", default_value="8"),
            DeclareLaunchArgument("publish_points", default_value="false"),
            DeclareLaunchArgument("enable_semantics", default_value="true"),
            DeclareLaunchArgument("enable_mapping", default_value="true"),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=stereo,
                    on_exit=[EmitEvent(event=Shutdown(reason="Stereo depth process exited"))],
                )
            ),
            RegisterEventHandler(OnProcessExit(target_action=ready, on_exit=inputs_ready)),
            stereo,
            ready,
        ]
    )
