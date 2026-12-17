# 常见问题

[仓库首页](../../README-cn.md)

## 目录

1. [镜像构建报缓存挂载错误](#1-镜像构建报缓存挂载错误)
2. [容器启动或工作区构建失败](#2-容器启动或工作区构建失败)
3. [启动后没有预期输出](#3-启动后没有预期输出)
4. [运行中退出或内存不足](#4-运行中退出或内存不足)

## 1. 镜像构建报缓存挂载错误

如果失败的构建指令是 `RUN --mount=type=cache`，且错误含有 `runc create failed: invalid mount ... bind mounts cannot have any filesystem-specific options applied`，通常是 rootless Podman 和旧版 runc 组合不支持该缓存挂载。回到 PC2 宿主机的仓库根目录，用 chroot 隔离重试。

```bash
BUILDAH_ISOLATION=chroot bash container/build_image.sh
```

该设置只对本次命令生效，已缓存的构建步骤可复用。

## 2. 容器启动或工作区构建失败

- `Missing readable dependency` 表示宿主机上的必需挂载不可读。先检查报错路径。缺少 `/home/agi/.aima/env/super_client.xml` 时，按机器人固件环境准备本机 DDS 配置。
- 找不到 `grid_map_msgs` 时，确认宿主机的 `/opt/ros/humble` 已安装该包，且该目录已挂载到容器。
- 移动工作区后遇到 CMake 缓存路径不一致，按[重启与清理](getting-started.md#6-重启与清理)清理生成物并重新构建。
- 启动时出现 `Package 'open_perception_bringup' not found`，确认构建打印 `Done.`，并在当前容器终端按[加载运行环境](usage-examples.md#1-加载运行环境)执行两个 `source` 命令。

## 3. 启动后没有预期输出

在已加载环境的容器终端，根据缺失的输出逐项排查。

1. **没有深度。** 检查左右相机服务及 `/tmp` 下的相机 socket 是否可见。确认标定文件是本机实测值，输入尺寸和 ROI 匹配。查看 `/open_perception/diagnostics` 的双目状态、配对及阶段耗时。
2. **有深度，地图或语义未就绪。** 核对启用模式。默认[就绪检查](../../src/open_perception_bringup/scripts/wait_for_inputs)最多等待 60 秒，要求校正图像、同坐标系的 CameraInfo 和 TF。用下方命令检查定位和相机安装链路。若只有一个节点看不到话题，核对 DDS 环境和订阅 QoS。地图发布后可用 `/open_perception/grid_diagnostics` 查看队列和处理耗时。
3. **有语义图像，未显示行人圈。** 检查该帧有无行人检测及有效深度。确认可视化订阅了 `/open_perception/person_markers`，并使用 `fixed_frame`（闭源定位为 `base_link`，开源定位为 `body_zup`）。
4. **TensorRT 引擎加载失败。** 核对 GPU 和 TensorRT 版本与随包引擎的目标环境是否匹配。更换平台或 TensorRT 版本时，使用为目标环境生成的引擎。

```bash
# 闭源定位
ros2 run tf2_ros tf2_echo map base_link
ros2 run tf2_ros tf2_echo base_link open_perception_left_rect_optical_frame

# 开源定位（fixed_frame:=body_zup）
ros2 run tf2_ros tf2_echo camera_init body_zup
ros2 run tf2_ros tf2_echo body_zup stereo_head_front
```

## 4. 运行中退出或内存不足

整机可用内存低于 3.5 GiB 时，内存保护拒绝启动。运行中低于 1.5 GiB 时，内存保护停止双目，launch 随双目退出而结束。先释放整机内存，再重新启动。

先看启动终端和 ROS launch 日志。内存保护日志默认在 `~/.ros/log/open_perception/`，设置 `ROS_LOG_DIR` 后在其 `open_perception/` 子目录。可用 `FFS_LOG_DIR` 单独指定目录。实现见 [ROS 双目入口](../../src/open_perception_bringup/scripts/stereo_node)和[内存保护脚本](../../tools/process_guard.py)。
