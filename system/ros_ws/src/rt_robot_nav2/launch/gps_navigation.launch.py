"""
GPS 导航启动文件
================
启动全套室外 GPS 导航组件:
  1. DM IMU (dm_imu)
  2. GPS 驱动 (nmea_serial_driver)
  3. GPS 上传节点 (gps_upload_node)
  4. GPS 航点跟踪节点 (gps_waypoint_follower)

用法:
  ros2 launch rt_robot_nav2 gps_navigation.launch.py \
    server_url:=https://www.xinxun.online
"""

from launch import LaunchDescription, conditions
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # ===== 参数 =====
    server_url_arg = DeclareLaunchArgument(
        "server_url",
        default_value="http://localhost:5000",
        description="Flask 服务器地址 (生产环境: https://www.xinxun.online)",
    )
    max_speed_arg = DeclareLaunchArgument(
        "max_speed",
        default_value="1.0",
        description="最大线速度 (m/s)",
    )
    use_gps_driver_arg = DeclareLaunchArgument(
        "use_gps_driver",
        default_value="true",
        description="是否启动 GPS 驱动",
    )
    use_imu_arg = DeclareLaunchArgument(
        "use_imu",
        default_value="true",
        description="是否启动 IMU",
    )

    server_url = LaunchConfiguration("server_url")
    max_speed = LaunchConfiguration("max_speed")
    use_gps_driver = LaunchConfiguration("use_gps_driver")
    use_imu = LaunchConfiguration("use_imu")

    # ===== IMU (可选) =====
    imu_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory("dm_imu"), "launch", "dm_imu.launch.py")
        ]),
        condition=conditions.IfCondition(use_imu),
    )

    # ===== GPS 驱动 (可选) =====
    # 默认启动 nmea_serial_driver, 如果使用双天线 RTK 请替换为:
    #   wheeltec_dual_rtk_driver_unicore.launch.py
    gps_driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(
                get_package_share_directory("nmea_navsat_driver"),
                "launch",
                "nmea_serial_driver.launch.py",
            )
        ]),
        condition=conditions.IfCondition(use_gps_driver),
    )

    # ===== GPS 上传节点 =====
    gps_upload_node = Node(
        package="rt_robot_nav2",
        executable="gps_upload_node.py",
        name="gps_upload_node",
        output="screen",
        parameters=[{
            "server_url": server_url,
            "publish_hz": 1.0,
        }],
    )

    # ===== GPS 航点跟踪节点 =====
    gps_waypoint_follower = Node(
        package="rt_robot_nav2",
        executable="gps_waypoint_follower.py",
        name="gps_waypoint_follower",
        output="screen",
        parameters=[{
            "server_url": server_url,
            "max_speed": max_speed,
            "loop_hz": 2.0,
            "kp_linear": 0.5,
            "kp_angular": 1.5,
            "approach_dist": 3.0,
            "stop_threshold": 1.0,
            "heading_offset": 0.0,
        }],
    )

    return LaunchDescription([
        server_url_arg,
        max_speed_arg,
        use_gps_driver_arg,
        use_imu_arg,
        imu_launch,
        gps_driver_launch,
        gps_upload_node,
        gps_waypoint_follower,
    ])
