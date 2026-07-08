# 智慧校园 · 具身智能服务系统

基于 **RK3588 + ROS 2 + Vue 3** 的混合部署架构，支持**端侧机器人独立运行**与**端云协同**两种模式，面向智慧校园场景提供自主巡检、实时监控、AI 分析、机械臂操作等一站式服务。

## 系统架构（混合部署）

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         ☁️ 云服务器（可选）                                 │
│              www.xinxun.online / Flask + Gunicorn                        │
│  ┌──────────┐ ┌──────────────┐ ┌──────────┐ ┌───────────────────────┐   │
│  │ 用户认证  │ │ AI 视觉分析   │ │ GPS 坐标  │ │ 数据持久化            │   │
│  │ (SQLite) │ │ (百度智能云)  │ │ 高德转换  │ │ 巡检报告 / 分析记录   │   │
│  └──────────┘ └──────────────┘ └──────────┘ └───────────────────────┘   │
└─────────────────────────┬────────────────────────────────────────────────┘
                          │ HTTP / WebSocket（按需连接）
┌─────────────────────────┴────────────────────────────────────────────────┐
│                    🖥️ 端侧机器人（RK3588 边缘计算）                         │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                Web 前端（Vue 3 SPA，运行于机器人）                  │   │
│  │  Dashboard │ Control │ Tasks │ AI Chat │ Map │ Perception │ ...  │   │
│  └──────────────────────────┬───────────────────────────────────────┘   │
│                             │ HTTP / WebSocket                          │
│  ┌──────────────────────────┴───────────────────────────────────────┐   │
│  │                   ROS 2 通信层（本地回环）                           │   │
│  │    WebSocket :8000 │ HTTP :8080 │ MQTT Broker │ Serial (UART)     │   │
│  └──────────┬──────────┬──────────┬──────────────────────────────────┘   │
│             │          │          │                                      │
│  ┌──────────▼┐ ┌──────▼──────┐ ┌▼───────────┐                         │
│  │ 自主导航    │ │ 垃圾收集    │ │ 基础驱动层   │                         │
│  │ EKF定位    │ │ YOLO目标检测 │ │ 底盘/IMU/    │                         │
│  │ AMap路径   │ │ 视觉伺服控制 │ │ LiDAR/SLAM  │                         │
│  │ DWA避障    │ │ 机械臂逆运动│ │ Nav2/micro- │                         │
│  │ PD轨迹跟踪  │ │ 自主抓取流程 │ │ ROS↔RT-     │                         │
│  └────────────┘ └────────────┘ └─────────────┘                         │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │              硬件层（RK3588 + RT-Thread 协处理器）                   │   │
│  │  电机 │ LiDAR │ IMU │ 深度相机 │ 机械臂 │ GPS │ 环境传感器        │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
```

### 部署模式说明

| 模式 | 适用场景 | 说明 |
|------|---------|------|
| **端侧独立模式** | 园区内网、无互联网环境 | 机器人本体运行完整 Web 前端 + ROS 2，浏览器通过局域网访问 :8080 即可操控 |
| **端云协同模式** | 远程监控、多机器人管理 | 端侧运行 ROS 2，云服务器提供 AI 分析、GPS 坐标转换、历史数据持久化、用户认证 |

**关键特性：** Web 前端直接部署在机器人（RK3588）上，即使云服务器离线，仍可本地局域网访问并操控机器人。

## 目录结构

```
D:\model\                          # Git 仓库根目录
├── system/ros_ws/src/             # ROS 2 工作区 (17 个包)
│   ├── chassis_controller/        #   底盘控制器 (C++)
│   ├── dm_imu/                    #   IMU 驱动 (Python)
│   ├── lslidar_driver/            #   雷神 LiDAR 驱动 (C++)
│   ├── lslidar_msgs/              #   LiDAR 自定义消息
│   ├── openslam_gmapping/         #   Gmapping SLAM 算法库
│   ├── robot_urdf/                #   机器人 URDF 模型
│   ├── slam_gmapping/             #   ROS 2 SLAM 节点
│   ├── rt_robot_nav2/             #   Navigation2 室内导航
│   ├── autonomous_navigation/     #   户外自主导航
│   ├── garbage_collection/        #   垃圾识别与收集
│   ├── astra_upload/              #   深度相机帧上传
│   ├── wheeltec_* / nmea_*        #   供应商 GPS 驱动
│   ├── servo_arm/                 #   机械臂控制代码
│   └── Orbbec_Doc/                #   深度相机文档与 ASR 语音识别
│
├── system/www.xinxun.online_k27ei/ # Web 云服务器（可选）
│   ├── app.py                     #   Flask 主服务器
│   ├── auth_service.py            #   用户认证服务
│   ├── baidu_client.py            #   百度 AI API 客户端
│   ├── ws_relay.py                #   WebSocket 中继
│   ├── camera_server.py           #   视频推流服务器
│   ├── templates/                 #   HTML 模板
│   └── assets/                    #   编译后的 Vue 3 SPA
│
├── system/.gitignore              # Git 忽略规则
├── system/README.md               # 详细使用文档
├── README.md                      # 本文件
├── .gitignore                     # Git 忽略规则（仓库根目录）
└── LICENSE                        # MIT 许可证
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
