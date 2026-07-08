"""
Garbage Collection Launch File
===============================
Launches the complete garbage recognition and autonomous collection subsystem.

  垃圾识别与自主作业子系统 — 文档第 2.3.2.6 节

Launches:
  - garbage_collection_node: main node with integrated detection + servo + arm control

Optional additional nodes (run separately):
  ros2 run garbage_collection yolo_detector   -- standalone YOLO detection
  ros2 run garbage_collection arm_controller  -- standalone arm controller
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_dir = get_package_share_directory('garbage_collection')
    config_file = os.path.join(pkg_dir, 'config', 'garbage_collection.yaml')

    camera_topic_arg = DeclareLaunchArgument(
        'camera_topic',
        default_value='/camera/image_raw',
        description='Camera image topic')
    use_rknn_arg = DeclareLaunchArgument(
        'use_rknn',
        default_value='false',
        description='Use RK3588 NPU (RKNN) for YOLO inference')

    # Main garbage collection node (state machine + visual servo + arm)
    garbage_collection_node = Node(
        package='garbage_collection',
        executable='garbage_collection_node',
        name='garbage_collection_node',
        output='screen',
        parameters=[config_file, {
            'camera_topic': LaunchConfiguration('camera_topic'),
            'use_rknn': LaunchConfiguration('use_rknn'),
        }],
        emulate_tty=True,
    )

    return LaunchDescription([
        camera_topic_arg,
        use_rknn_arg,
        garbage_collection_node,
    ])
