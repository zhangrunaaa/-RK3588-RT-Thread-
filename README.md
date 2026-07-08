# 智慧校园 · 具身智能服务系统

基于 ROS 2 的室外自主导航与垃圾收集机器人系统，搭配 Web 远程监控云平台。

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                   Web 云平台 (www.xinxun.online)                   │
│  Flask + Vue 3 SPA | GPS追踪 | 视频推流 | AI分析 | WebSocket中继 │
└─────────────────────────┬───────────────────────────────────────┘
                          │ HTTP / WebSocket
┌─────────────────────────┴───────────────────────────────────────┐
│                   ROS 2 机器人系统 (RK3588)                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ 自主导航子系统 │  │ 垃圾收集子系统 │  │ 基础驱动层            │  │
│  │ EKF定位       │  │ YOLO目标检测  │  │ 底盘控制 / IMU / LiDAR│  │
│  │ AMap路径规划  │  │ 视觉伺服控制  │  │ SLAM建图 / Nav2导航   │  │
│  │ PD轨迹跟踪    │  │ 机械臂逆运动学│  │ 麦克纳姆轮底盘        │  │
│  │ DWA避障      │  │ 自主抓取流程  │  │ micro-ROS ↔ RT-Thread  │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
D:\model\
├── ros_ws/ros_ws/src/          # ROS 2 工作区 (17 个包)
│   ├── chassis_controller/     #   底盘控制器 (C++)
│   ├── dm_imu/                 #   IMU 驱动 (Python)
│   ├── lslidar_driver/         #   雷神 LiDAR 驱动 (C++)
│   ├── lslidar_msgs/           #   LiDAR 自定义消息
│   ├── openslam_gmapping/      #   Gmapping SLAM 算法库
│   ├── robot_urdf/             #   机器人 URDF 模型
│   ├── slam_gmapping/          #   ROS 2 SLAM 节点
│   ├── rt_robot_nav2/          #   Navigation2 室内导航
│   ├── autonomous_navigation/  #   【新增】户外自主导航
│   ├── garbage_collection/     #   【新增】垃圾识别与收集
│   ├── astra_upload/           #   深度相机帧上传
│   ├── wheeltec_* / nmea_*     #   供应商 GPS 驱动
│   ├── servo_arm/              #   机械臂控制代码
│   └── Orbbec_Doc/             #   深度相机文档与 ASR 语音识别
│
├── www.xinxun.online_k27ei/    # Web 云平台
│   ├── app.py                  #   Flask 主服务器
│   ├── auth_service.py         #   用户认证服务
│   ├── baidu_client.py         #   百度 AI API 客户端
│   ├── ws_relay.py             #   WebSocket 中继
│   ├── camera_server.py        #   视频推流服务器
│   ├── templates/              #   HTML 模板
│   └── assets/                 #   编译后的 Vue 3 SPA
│
├── README.md                   # 本文件
├── LICENSE                     # MIT 许可证
└── .gitignore                  # Git 忽略规则
```

## 硬件平台

| 组件 | 型号 |
|------|------|
| 主控 | RK3588 (ARM Linux) |
| 实时协处理器 | STM32 / RT-Thread (micro-ROS) |
| 激光雷达 | 雷神 N10_P (0.2-200m) |
| IMU | DM 系列 (串口 921600bps) |
| 深度相机 | Orbbec Astra Pro |
| GPS | 千寻 RTK (双天线) |
| 底盘 | 四轮麦克纳姆轮 |
| 机械臂 | 4-DOF 舵机臂 |

## 快速开始

### 环境要求

- Ubuntu 20.04 / ROS 2 Foxy (或 Ubuntu 22.04 / ROS 2 Humble)
- Python 3.8+
- 安装 `colcon` 构建工具

### 编译 ROS 2 工作区

```bash
cd ros_ws/ros_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

### 启动 Web 云平台

```bash
cd www.xinxun.online_k27ei
pip install flask gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 配置高德地图 API

编辑 `ros_ws/ros_ws/src/autonomous_navigation/config/autonomous_navigation.yaml`，填入您的 AMap API Key：

```yaml
amap_api_key: "您的Key"
```

## 许可证

本项目核心模块使用 MIT 许可证。部分第三方驱动（lslidar_driver、openslam_gmapping）遵循其原始许可证（GPL v3、CC-BY-NC-SA）。
