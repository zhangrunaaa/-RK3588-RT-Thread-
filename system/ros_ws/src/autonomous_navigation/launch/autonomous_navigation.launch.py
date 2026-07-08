"""Launch file for autonomous navigation node."""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare('autonomous_navigation')

    config_path = PathJoinSubstitution([
        pkg_share, 'config', 'autonomous_navigation.yaml',
    ])

    autonomous_navigation_node = Node(
        package='autonomous_navigation',
        executable='autonomous_navigation_node',
        name='autonomous_navigation_node',
        output='screen',
        parameters=[config_path],
        emulate_tty=True,
    )

    return LaunchDescription([
        autonomous_navigation_node,
    ])
