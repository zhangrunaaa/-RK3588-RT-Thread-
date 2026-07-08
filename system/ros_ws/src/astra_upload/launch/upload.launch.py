"""astra_upload 启动文件 — 启动相机帧上传节点。"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='astra_upload',
            executable='upload_node',
            name='astra_upload_node',
            output='screen',
            parameters=[{
                'server_url': 'https://39.96.8.220:13326/upload',
                'camera_index': 0,
                'fps': 1.0,
                'width': 640,
                'height': 480,
                'jpeg_quality': 80,
                'verify_ssl': False,
            }],
            # 自动重启（节点崩溃时重新启动）
            emulate_tty=True,
            respawn=True,
            respawn_delay=3.0,
        ),
    ])
