# 智慧校园 · 具身智能服务系统

基于 **RK3588 + ROS 2 + Vue 3** 的多功能机器人远程管理平台，面向智慧校园场景提供自主巡检、实时监控、AI 分析、机械臂操作等一站式服务。

![Vue 3](https://img.shields.io/badge/Frontend-Vue_3-4FC08D?logo=vuedotjs)
![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros)
![Flask](https://img.shields.io/badge/Backend-Flask-000000?logo=flask)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite)
![RK3588](https://img.shields.io/badge/Hardware-RK3588-red)

---

## 目录

- [系统架构](#系统架构)
- [核心功能](#核心功能)
- [技术栈](#技术栈)
- [硬件依赖](#硬件依赖)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
  - [前端开发](#前端开发)
  - [后端云服务器](#后端云服务器)
  - [机器人部署](#机器人部署)
  - [一键启动](#一键启动)
- [API 概览](#api-概览)
- [控制链路](#控制链路)
- [常见问题](#常见问题)

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Web 前端 (Vue 3 SPA)                     │
│   Dashboard │ Control │ Tasks │ AI Chat │ Map │ Perception  │
│   ArmControl │ Environment │ Settings  (共 9 视图)          │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP / WebSocket
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              ROS 2 节点 (web_keyboard_teleop)                │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│   │ WebSocket│  │   HTTP   │  │   MQTT   │  │  Serial   │  │
│   │ :8000    │  │ :8080    │  │  Broker  │  │   Port    │  │
│   └──────────┘  └──────────┘  └──────────┘  └───────────┘  │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
┌──────────────┐ ┌──────────┐ ┌──────────┐
│  底盘控制    │ │  SLAM    │ │  GPS 导航 │
│ chassis_    │ │ gmapping │ │ rt_robot_ │
│ controller  │ │          │ │ nav2     │
└──────────────┘ └──────────┘ └──────────┘
         ▼             ▼             ▼
┌─────────────────────────────────────────────┐
│              硬件层 (RK3588)                  │
│  ┌──────┐ ┌──────────┐ ┌──────┐ ┌────────┐  │
│  │ 电机  │ │ LiDAR    │ │ IMU  │ │ 深度相机│  │
│  └──────┘ └──────────┘ └──────┘ └────────┘  │
│  ┌──────┐ ┌──────────┐ ┌──────────────┐     │
│  │ 机械臂│ │ GPS 模块 │ │ 环境传感器   │     │
│  └──────┘ └──────────┘ └──────────────┘     │
└─────────────────────────────────────────────┘

                  ☁️ 云服务器 (可選)
┌─────────────────────────────────────────────────────────────┐
│         Flask + Gunicorn (www.xinxun.online)                │
│   Auth │ GPS 转换 │ AI 分析(百度) │ 报告 CRUD │ WS 中继    │
└─────────────────────────────────────────────────────────────┘
```

系统采用**端-云协同**架构：机器人本体 (RK3588) 运行 ROS 2 完成实时控制与感知，可选配云服务器处理 AI 分析、坐标转换和数据持久化。

---

## 核心功能

| 模块 | 功能 |
|------|------|
| 🏠 **系统首页** | 系统状态总览、环境快照、快捷操作入口 |
| 🎮 **驾驶操控** | 实时视频监控 + WASDQE 键盘/触屏遥操作 + GPS 叠加 |
| 📋 **任务调度** | 巡检任务创建与管理、队列调度、历史报告 CRUD |
| 🤖 **AI 对话** | 文字/语音交互，智能规划巡检路线与机械臂任务 |
| 🗺 **环境地图** | 高德地图实时定位、路况显示、坐标追踪 (WGS-84 ↔ GCJ-02) |
| 👁 **感知视图** | 摄像机画面 + 目标检测框叠加、LiDAR 点云可视化 |
| 🦾 **机械臂控制** | 6 关节独立控制 + 夹爪操作 + 预设动作序列 |
| 📊 **环境监测** | 温湿度/空气质量/光照 实时图表 (Chart.js) + 告警记录 |
| ⚙ **系统设置** | WebSocket/视频流地址、告警阈值等参数配置 |

### 特色能力

- **自主导航**：基于 Nav2 + AMCL + DWB 的室内自主导航，以及 GPS 路径跟踪
- **障碍物规避**：LiDAR 实时避障，保障运行安全
- **AI 视觉分析**：集成百度智能云图像理解，支持场景识别与目标检测
- **WebSocket 实时通信**：前端与机器人双向低延迟通信
- **MQTT 传感器桥接**：支持 LD6002 等外接传感器数据接入

---

## 技术栈

| 层级 | 技术 |
|------|------|
| **前端** | Vue 3 (Composition API) + Vite + Pinia + Vue Router + Chart.js + Three.js |
| **机器人框架** | ROS 2 Humble (Humble Hawksbill) |
| **后端 (云)** | Flask + Gunicorn + WebSocket (gevent) |
| **数据库** | SQLite (auth.db / ai_analysis.db / reports.db) |
| **AI 服务** | 百度智能云图像理解 API |
| **定位导航** | Nav2 (AMCL + DWB) + SLAM Gmapping + GPS (WGS-84 / GCJ-02) |
| **硬件平台** | RK3588 边缘计算板 / 差速底盘 / 激光雷达 / IMU / 深度相机(Orbbec) / 机械臂 |
| **通信协议** | WebSocket / HTTP REST / MQTT / Serial (UART) |

---

## 硬件依赖

| 硬件 | 型号 / 说明 |
|------|------------|
| 主控板 | Rockchip RK3588 (推荐) 或任何运行 ROS 2 的 Linux SBC |
| 底盘 | 差速驱动底盘，支持 ROS 2 `cmd_vel` 接口 |
| 激光雷达 | 雷神系列 M10 / N10 / L10 (lslidar_driver) |
| IMU | DM 系列串口 IMU |
| 深度相机 | Orbbec Astra Pro (可选) |
| GPS 模块 | Wheeltec GPS 模块 (可选) |
| 机械臂 | 6 自由度 + 夹爪 (可选) |
| 环境传感器 | 温湿度 / 空气质量 / 光照传感器 (可选) |

---

## 项目结构

```
├── ros_ws/                              # ROS 2 工作空间
│   ├── car_control/                     # 车辆控制 ROS 2 包 + Web 前端
│   │   ├── car_patrol/
│   │   │   └── web_keyboard_teleop.py   # 主节点 (WebSocket + HTTP + MQTT)
│   │   ├── config/                      # ROS 2 参数配置
│   │   ├── launch/                      # 启动文件
│   │   └── web/                         # Vue 3 前端源码
│   │       └── src/
│   │           ├── views/               # 9 个页面组件
│   │           ├── stores/              # Pinia 状态管理 (5 stores)
│   │           ├── composables/         # 可复用逻辑
│   │           └── components/          # UI 组件
│   ├── src/                             # ROS 2 源码包
│   │   ├── chassis_controller/          # 底盘控制 (C++)
│   │   ├── dm_imu/                      # IMU 驱动 (Python)
│   │   ├── lslidar_driver/              # 激光雷达驱动 (C++)
│   │   ├── lslidar_msgs/               # 激光雷达消息定义 (C++)
│   │   ├── openslam_gmapping/           # SLAM 算法库 (C++)
│   │   ├── slam_gmapping/               # ROS 2 SLAM 节点 (C++)
│   │   ├── robot_urdf/                  # URDF 模型 + 3D 网格
│   │   ├── rt_robot_nav2/              # Nav2 导航集成
│   │   ├── servo_arm/                   # 机械臂控制 (Python)
│   │   ├── astra_upload/               # 相机帧上传 (Python)
│   │   ├── autonomous_navigation/       # 自主导航 (Python)
│   │   ├── garbage_collection/          # 垃圾清理 (Python)
│   │   └── Orbbec_Doc/                  # 深度相机文档
│   ├── start_system.sh                  # 一键启动脚本
│   └── usb_auto_setup.sh               # USB/串口权限配置
│
└── www.xinxun.online_k27ei/             # 云服务器 (可选)
    ├── app.py                           # Flask 主应用 (30+ API)
    ├── auth_service.py                  # 用户认证 (SQLite)
    ├── baidu_client.py                  # 百度智能云 AI 客户端
    ├── ws_relay.py                      # WebSocket 中继
    ├── camera_server.py                 # 视频流 + AI 服务
    ├── .env                             # API 凭证配置
    └── assets/                          # Vue 3 构建产物
```

---

## 快速开始

### 前端开发

仅需 Node.js，无需 ROS 环境：

```bash
cd ros_ws/car_control/web
npm install
npm run dev          # 开发服务器 → http://localhost:5173
npm run build        # 生产构建 → dist/
```

### 后端云服务器

```bash
cd www.xinxun.online_k27ei
pip install -r requirements.txt    # 或手动安装 flask gunicorn gevent httpx
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

WebSocket 中继（可选）：

```bash
python ws_relay.py
```

### 机器人部署

需要 ROS 2 Humble 环境：

```bash
cd ros_ws
colcon build --packages-select car_patrol
source install/setup.bash
ros2 launch car_patrol web_keyboard_teleop.launch.py
# 浏览器访问 http://<机器人IP>:8080
```

### 一键启动

```bash
./ros_ws/start_system.sh              # 核心系统（前端 + 操控 + 机械臂）
./ros_ws/start_system.sh --full       # 完整系统（含 GPS + 摄像头 + AI）
./ros_ws/start_system.sh --no-arm     # 核心系统，禁用机械臂
```

启动后访问 **http://localhost:8080**，默认账号 `admin / admin123`。

---

## API 概览

云服务器提供的主要 API 端点：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/auth/login` | POST | 用户登录 |
| `/api/gps/convert` | POST | WGS-84 ↔ GCJ-02 坐标转换 |
| `/api/ai/analyze` | POST | 百度智能云图像分析 |
| `/api/reports` | GET/POST | 巡检报告 CRUD |
| `/api/video/upload` | POST | 视频帧上传 |
| `/ws` | WebSocket | 机器人双向实时通信中继 |

---

## 控制链路

```
键盘 / Nav2 规划
       │
       ▼
  /cmd_vel_cmd
       │
       ▼
  obstacle_avoidance (避障)
       │
       ▼
  /cmd_vel
       │
       ▼
  micro-ROS → RT-Thread → 电机

GPS 坐标流:
  机器人 GPS (WGS-84)
       │
       ▼
  云服务器坐标转换
       │
       ▼
  高德地图 (GCJ-02)
```

---

## 常见问题

**连接不上机器人？**
确保未拦截 8000/8080 端口，检查 WebSocket 地址配置（系统设置页）。

**视频不显示？**
确认视频流地址正确且格式兼容（MJPEG 最通用）。

**地图显示"请配置 API Key"？**
在 `MapView.vue` 中填入高德地图 API Key。

**传感器数据收不到？**
确认 `mqtt_enabled: true`，MQTT Broker (`broker.emqx.io`) 正在运行。

**如何修改默认连接 IP？**
进入「系统设置」页面修改 WebSocket 主机地址。

---

## 开源许可

本项目仅供学习和参考。
