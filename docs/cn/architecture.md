# open_perception 架构

[English](../en/architecture.md) · [接口参考](interfaces.md) · [使用示例](usage-examples.md)

## 目录

1. [运行模式](#1-运行模式)
2. [运行时序](#2-运行时序)
3. [关键等待与降级](#3-关键等待与降级)

## 1. 运行模式

| 模式 | Launch 参数 | 数据路径 |
| --- | --- | --- |
| 纯双目 | `enable_mapping:=false enable_semantics:=false` | 双目校正、深度和内参。跳过输入就绪检查，可独立于定位运行。 |
| 完整感知（默认） | 两项均为 `true` | 双目输出、CUDA 几何地图、YOLO 分割图和深度支持的行人标记。 |

地图和语义可分别启用。任一启用都会启动 `wait_for_inputs`，只有语义启用时，检查成功才会启动 YOLO。两种模式均可用 `stereo_model` 选择 FFS（默认）或 LAS2-H，用 `publish_points:=true` 开启彩色点云。 [Launch 参数](usage-examples.md#5-启动参数)

## 2. 运行时序

横向从左到右是启动入口、上游输入、感知节点和下游订阅者。时间从上往下读。左右目分别取帧，双目节点配对后生成深度。YOLO 可在深度生成前开始处理校正图像。地图与双目话题的到达顺序取决于各自的进程调度。

```mermaid
sequenceDiagram
    participant Launch as 启动入口
    box 上游输入
        participant L as 左目相机
        participant R as 右目相机
        participant TF as 上游 TF
    end
    box 感知节点与进程
        participant S as 双目节点<br/>stereo_node
        participant Ready as 就绪检查<br/>wait_for_inputs
        participant T as 地图 TF 进程
        participant M as 地图发布进程
        participant Y as YOLO 语义节点<br/>yolo_seg_node
    end
    participant D as ROS 2 下游订阅者

    Note over L,D: 初始化
    Launch->>S: 启动双目节点，加载标定并广播相机静态 TF
    opt 地图启用
        S->>T: 启动 TF 接收进程
        S->>M: 启动地图发布进程
    end
    opt 地图或语义启用，与双目独立启动
        Launch->>Ready: 订阅校正图像、CameraInfo 和 TF
    end
    S->>L: 连接左目 Unix socket
    S->>R: 连接右目 Unix socket

    Note over L,D: 输入就绪
    L-->>S: 左目 NV12 DMA-BUF 和采集时间戳
    R-->>S: 右目 NV12 DMA-BUF 和采集时间戳
    S->>S: 等到首对有效帧后加载所选 TensorRT 引擎
    S->>S: 取后续帧对，开始 GPU 处理与双目输出
    opt 启动了就绪检查
        S-->>Ready: 校正图像、CameraInfo、相机静态 TF
        TF-->>Ready: 定位和相机安装 TF
        break 60 秒内未就绪
            Ready-->>Launch: 非零退出，触发 launch 关闭
        end
        Ready-->>Launch: 图像、内参和 TF 就绪，退出码 0
        opt 语义启用
            Launch->>Y: 启动 YOLO，加载模型并订阅双目输出
        end
    end

    Note over L,D: 持续处理及发布
    loop 后续帧
        L-->>S: 左目帧
        R-->>S: 右目帧
        S->>S: 按采集时间戳配对，默认容差 1 ms
        opt 地图启用
            TF-->>T: 定位和相机安装 TF
            S-->>T: 相机静态 TF
            T-->>S: 通过共享槽提供最新位姿快照
            S->>S: 检查该帧能否更新地图
        end
        S->>S: GPU 校正与裁剪
        S-->>D: 校正图像与 CameraInfo
        opt YOLO 运行中
            S-->>Y: 提前发布的校正图像及可用内参
        end
        par 双目推理与几何地图计算
            S->>S: 双目推理、深度和稀疏点云计算
            opt 地图启用且该帧位姿有效
                S->>S: 根据深度和地面高度阈值更新 CUDA 地图
                S-->>M: 写入最新地图快照并通知发布进程
            end
            par 双目输出
                S-->>D: 深度
                opt 彩色点云启用
                    S-->>D: points
                end
                opt YOLO 运行中
                    S-->>Y: 深度按采集时间戳入缓存
                end
            and 地图进程独立发布
                opt 有可发布的地图快照
                    M-->>D: grid_map、occupancy_grid（各话题有订阅才发布）
                end
            end
        and YOLO 语义处理
            opt YOLO 运行中
                Y->>Y: 用校正图像做分割和跟踪
                Y->>Y: 等待同一时间戳的深度（默认 0.5 秒）
                alt 收到匹配深度
                    Y-->>D: yolo_seg_image（启用且有订阅）
                    Y-->>D: person_markers（有订阅且投影 TF 可用）
                else 等待超时
                    Y->>Y: 丢弃本帧，继续处理后续帧
                end
            end
        end
    end

    Note over L,D: 停止
    Launch->>S: Ctrl+C 或 launch 关闭
    S->>S: 断开相机连接，停止并回收工作线程
    opt 地图进程已启动
        S->>T: 关闭父进程监控管道，回收进程
        S->>M: 关闭父进程监控管道，回收进程
    end
    opt YOLO 已启动
        Launch->>Y: 请求停止，唤醒等待并回收工作线程
    end
```

## 3. 关键等待与降级

- **双目输入。** 左右目帧独立接收并在有界队列中配对。引擎加载前和运行中等待帧对的默认上限均为 10 秒。超时后双目节点退出，launch 随之关闭。图像和深度使用同一左目采集时间戳。 [双目节点](../../live/stereo_node.py)
- **启动检查。** 校正图像需在最近 1 秒内收到，CameraInfo 的坐标帧须与图像一致，且须能查到 `fixed_frame → open_perception_left_rect_optical_frame`、`base_link`，以及世界系到 `fixed_frame` 的变换（闭源定位查 `map → base_link`，开源定位查 `camera_init → body_zup`）。检查在双目运行期间进行，校验项为图像、内参和 TF。 [就绪检查](../../src/open_perception_bringup/scripts/wait_for_inputs)
- **地图位姿。** 地图从共享槽读取最新 TF，使用相机到 `fixed_frame` 的变换。位姿快照缺失、过期或相机变换不可用时跳过该帧地图，双目深度继续输出。启动检查只确认 TF 能查到；历史融合还要求世界系到 `fixed_frame` 的时间戳在新鲜度窗口内，且其姿态保持竖直轴对齐。闭源定位的 `map → base_link` 需由定位保证纯偏航；开源定位的 `camera_init → body_zup` 按构造满足。不满足时仍可生成当前帧地图，但会重置历史，因此有地图输出不代表定位正常。发布进程可跳过已覆盖或过期的快照。 [地图 IPC](../../live/threshold_map_ipc.py) · [地图位姿策略](../../live/threshold_map.py)
- **语义输出。** YOLO 用同时间戳的深度处理当前分割结果，行人标记还需有效深度和投影 TF。此 launch 关闭 YOLO 自身的几何建图功能，CUDA 地图独立于语义结果。 [YOLO 节点](../../src/open_perception_bringup/open_perception/yolo_seg_node.py)
