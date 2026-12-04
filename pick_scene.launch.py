"""Run Clearpath's simulator and expose Gazebo grasp feedback to ROS."""
from pathlib import Path
from tempfile import NamedTemporaryFile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start_gazebo(context):
    """独立启动服务器与窗口，避免组合入口在 fork 后卡住服务器。"""
    import os
    from shlex import quote
    from clearpath_config.clearpath_config import ClearpathConfig

    clearpath = Path(get_package_share_directory('clearpath_gz'))
    ros_gz = Path(get_package_share_directory('ros_gz_sim')) / 'launch/gz_sim.launch.py'
    world = LaunchConfiguration('world').perform(context)
    world_file = Path(__file__).parent / 'worlds' / f'{world}.sdf'
    setup = LaunchConfiguration('setup_path').perform(context)
    namespace = ClearpathConfig(str(Path(setup) / 'robot.yaml')).system.namespace
    topic = f'/{namespace}/cmd_vel' if namespace not in ('', '/') else '/cmd_vel'
    config = (clearpath / 'config/gui.config').read_text().replace(
        '<plugin filename="Teleop">', f'<plugin filename="Teleop">\n    <topic>{topic}</topic>')
    with NamedTemporaryFile(mode='w', suffix='.config', prefix='husky_gui_', delete=False) as out:
        out.write(config)
        gui_config = Path(out.name)
    packages = [str(Path(p) / 'share') for p in os.environ.get('AMENT_PREFIX_PATH', '').split(':') if p]
    resources = ':'.join([str(Path(__file__).parent / 'worlds'), str(clearpath / 'worlds'),
                          *packages, os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')])
    def gazebo(arguments):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(ros_gz)),
                                         launch_arguments={'gz_args': arguments,
                                                           'on_exit_shutdown': 'true'}.items())
    return [
        SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', resources),
        RegisterEventHandler(OnShutdown(on_shutdown=[
            OpaqueFunction(function=lambda _: gui_config.unlink(missing_ok=True))])),
        gazebo(f'{quote(str(world_file))} -s -r -v 4'),
        TimerAction(period=1.0, actions=[gazebo(f'-g -v 4 --gui-config {quote(str(gui_config))}')]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge',
             arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'], output='screen'),
    ]


def generate_launch_description():
    clearpath = Path(get_package_share_directory('clearpath_gz'))
    world = LaunchConfiguration('world')
    pose_topic = ['/world/', world, '/pose/info']
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(clearpath / 'launch/robot_spawn.launch.py')),
        launch_arguments={
            'setup_path': LaunchConfiguration('setup_path'),
            'world': world,
            'x': '-2.2',
        }.items(),
    )
    feedback = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='husky_pick_feedback',
        arguments=[
            [*pose_topic, '@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V'],
            '/husky_pick/carton_contacts@ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts',
            '/husky_pick/yellow_contacts@ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts',
            '/husky_training/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/husky_training/rgbd/image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/husky_training/rgbd/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/husky_training/rgbd/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
        ],
        remappings=[(pose_topic, '/husky_pick/poses')],
        output='screen',
    )
    return LaunchDescription([DeclareLaunchArgument('setup_path'),
                              DeclareLaunchArgument('world', default_value='husky_training'),
                              OpaqueFunction(function=start_gazebo), simulation, feedback])
