"""启动建图学习界面。

mapping=true  时：雷达 + 里程计进入 slam_toolbox，产生 2D /map。
mapping=false 时：不建图，只在 RViz 显示清洗后雷达和 RGB-D 点云。

注意：slam_toolbox 生成的是平面占据图；深度点云是独立的 3D 实时观测，
它不会自动变成 3D SLAM 地图。
"""

from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start_mapping(context):
    """根据 mapping 开关选择是否加入 slam_toolbox，传感器转换节点始终启动。"""
    workspace = Path(__file__).resolve().parent
    mapping = LaunchConfiguration('mapping').perform(context) == 'true'
    actions = [ExecuteProcess(
        cmd=[sys.executable, str(workspace / 'mapping_sensors.py'), '--ros-args', '-p', 'use_sim_time:=true'],
        name='husky_mapping_sensors', output='screen',
    )]
    if mapping:
        toolbox = Path(get_package_share_directory('slam_toolbox'))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(toolbox / 'launch/online_async_launch.py')),
            launch_arguments={'use_sim_time': 'true', 'slam_params_file': str(workspace / 'mapping.yaml')}.items(),
        ))
    actions.append(Node(package='rviz2', executable='rviz2', name='husky_mapping_rviz',
                        arguments=['-d', str(workspace / 'mapping.rviz'), '-f',
                                   'learning_map' if mapping else 'learning_odom'],
                        parameters=[{'use_sim_time': True}], output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mapping', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=start_mapping),
    ])
