"""保存地图上的定位、导航和自主任务启动器。

数据流：Gazebo 里程计/雷达 -> mapping_sensors.py -> learning_* TF 和清洗雷达
       -> AMCL 在保存地图上定位 -> Nav2 规划 -> 安全层转发底盘速度。

本文件支持四种组合：单独导航、地图抓放、一键完整抓放、隔壁房间寻物。
它只组装节点和参数，不在这里编写具体抓取算法。
"""

from copy import deepcopy
from pathlib import Path
from shutil import copytree
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap
import yaml


def merge_parameters(defaults, overrides):
    """递归覆盖 Nav2 默认参数，保留未在 navigation.yaml 中出现的官方项。"""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(defaults.get(key), dict):
            merge_parameters(defaults[key], value)
        else:
            defaults[key] = value
    return defaults


def choose_map(workspace, requested):
    """选择地图 YAML，并提前检查其引用的占据图是否存在。"""
    if requested:
        path = Path(requested).expanduser()
        if not path.is_absolute():
            path = workspace / path
    else:
        saved = list((workspace / 'maps').glob('*.yaml'))
        if not saved:
            raise RuntimeError('maps/ 中没有保存的地图，请先执行「保存 SLAM 地图」。')
        path = max(saved, key=lambda item: item.stat().st_mtime_ns)
    if not path.is_file():
        raise RuntimeError(f'找不到地图配置 {path}。')
    data = yaml.safe_load(path.read_text())
    image = data.get('image') if isinstance(data, dict) else None
    if not image or not (path.parent / image).is_file():
        raise RuntimeError(f'地图 {path.name} 缺少可以读取的地图图像。')
    return path.resolve()


def start_navigation(context):
    """OpaqueFunction 回调：根据启动参数拼装本轮所有 ROS 节点。"""
    workspace = Path(__file__).resolve().parent
    run_pick = LaunchConfiguration('run_pick').perform(context).lower() == 'true'
    search_room = LaunchConfiguration('search_room').perform(context).lower() == 'true'
    auto_localize = LaunchConfiguration('auto_localize').perform(context).lower() == 'true'
    full_sim = LaunchConfiguration('full_sim').perform(context).lower() == 'true'
    bringup = Path(get_package_share_directory('nav2_bringup'))
    requested_map = LaunchConfiguration('map').perform(context)
    saved_map = choose_map(workspace, requested_map or ('maps/room_search/layout.yaml' if search_room else ''))
    defaults = yaml.safe_load((bringup / 'params/nav2_params.yaml').read_text())
    config = merge_parameters(defaults, yaml.safe_load((workspace / 'navigation.yaml').read_text()))
    if auto_localize:
        config['amcl']['ros__parameters']['max_particles'] = 6000
    if run_pick or search_room:
        # 自主操作需要把 Nav2 的粗定位交给近场精停，因此这里
        # 允许 8 cm 交接误差，并让控制器先处理较大的朝向差。
        # Match the position error budget in base_navigation.NAV_HANDOFF_TOLERANCE.
        controller = config['controller_server']['ros__parameters']
        for plugin in ('general_goal_checker', 'FollowPath'):
            controller[plugin]['xy_goal_tolerance'] = 0.08
        controller['progress_checker'].update(
            plugin='nav2_controller::PoseProgressChecker', required_movement_angle=0.20)
        controller['FollowPath'].update(
            plugin='nav2_rotation_shim_controller::RotationShimController',
            primary_controller='dwb_core::DWBLocalPlanner',
            angular_dist_threshold=0.65, angular_disengage_threshold=0.32,
            forward_sampling_distance=0.30, rotate_to_heading_angular_vel=0.35,
            max_angular_accel=0.8, simulate_ahead_time=1.0)
    if search_room:
        controller['general_goal_checker']['yaw_goal_tolerance'] = 0.08
        controller['FollowPath'].update(acc_lim_x=.18, decel_lim_x=-.18,
                                        acc_lim_theta=.45, decel_lim_theta=-.45,
                                        max_angular_accel=.45)
        lane = deepcopy(controller['FollowPath'])
        lane.update(plugin='dwb_core::DWBLocalPlanner', min_vel_x=0., max_vel_x=.18, max_speed_xy=.18)
        lane['PathDist.scale'] = 48.0
        lane['PathAlign.forward_point_distance'] = .20
        controller['controller_plugins'].append('LaneApproach')
        controller['LaneApproach'] = lane
        # 载物收臂后沿原走廊倒车返程，避免再插入两次原地掉头。
        reverse = deepcopy(controller['FollowPath'])
        # 上限略高于零，确保 Humble 的浮点速度迭代器能显式插入纯旋转的零线速度样本。
        # 主体仍沿负 X 返程；终点允许极低速向前修正。
        reverse.update(plugin='dwb_core::DWBLocalPlanner', min_vel_x=-.12, max_vel_x=.015,
                       max_speed_xy=.12, acc_lim_x=.18, decel_lim_x=-.18,
                       acc_lim_theta=.45, decel_lim_theta=-.45, max_vel_theta=.40,
                       trans_stopped_velocity=.012, sim_time=2.0,
                       critics=['RotateToGoal', 'Oscillation', 'ObstacleFootprint',
                                'PathAlign', 'PathDist', 'GoalDist'])
        reverse['PathAlign.forward_point_distance'] = -.12
        controller['controller_plugins'].append('ReturnReverse')
        controller['ReturnReverse'] = reverse
        config['velocity_smoother']['ros__parameters'].update(
            smoothing_frequency=30.0, max_accel=[.18, 0., .45], max_decel=[-.18, 0., -.45])
    with NamedTemporaryFile(mode='w', prefix='husky_nav2_', suffix='.yaml', delete=False) as out:
        yaml.safe_dump(config, out, sort_keys=False)
        params = Path(out.name)

    rviz_config = workspace / 'navigation.rviz'
    nav_remaps = [
        SetRemap(src='odom', dst='/a200_0000/platform/odom'),
        SetRemap(src='cmd_vel', dst='cmd_vel_nav'),
        SetRemap(src='cmd_vel_smoothed', dst='/husky_navigation/cmd_vel'),
    ]
    cleanup = [OpaqueFunction(function=lambda _: params.unlink(missing_ok=True))]
    simulation = []
    if full_sim:
        # 每轮复制一份临时机器人配置，避免向工作区的 xacro 中写入临时传感器。
        sim_directory = TemporaryDirectory(prefix='husky_full_')
        setup = Path(sim_directory.name) / 'clearpath'
        copytree(workspace / 'clearpath', setup)
        cleanup.append(OpaqueFunction(function=lambda _: sim_directory.cleanup()))
        # Clearpath starts the next generator from a process-exit callback. Its launch arguments
        # must remain in scope until those callbacks have spawned the robot.
        simulation.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(workspace / 'pick_scene.launch.py')),
            launch_arguments={'setup_path': str(setup), 'world': 'husky_search' if search_room else 'husky_training'}.items(),
        ))
        moveit_setup = Path(sim_directory.name) / 'moveit'
        copytree(workspace / 'clearpath', moveit_setup)
        simulation.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(workspace / 'pick_moveit.launch.py')),
            launch_arguments={'moveit_setup_path': str(moveit_setup)}.items(),
        ))
    if run_pick:
        # 抓放节点独占 NavigateToPose，RViz 不再显示可以人工发目标的工具，
        # 避免人工目标抢占自主任务的 action。
        # Humble remaps each action service and topic after expanding the action name.
        for endpoint in ('send_goal', 'get_result', 'cancel_goal', 'feedback', 'status'):
            suffix = f'/_action/{endpoint}'
            nav_remaps.append(SetRemap(src=f'/navigate_to_pose{suffix}',
                                       dst=f'/husky_pick/navigate_to_pose{suffix}'))
        rviz = yaml.safe_load(rviz_config.read_text())
        rviz['Panels'] = [panel for panel in rviz['Panels'] if panel['Class'] != 'nav2_rviz_plugins/Navigation 2']
        tools = rviz['Visualization Manager']['Tools']
        rviz['Visualization Manager']['Tools'] = [tool for tool in tools
                                                 if tool['Class'] != 'nav2_rviz_plugins/GoalTool']
        with NamedTemporaryFile(mode='w', prefix='husky_pick_', suffix='.rviz', delete=False) as out:
            yaml.safe_dump(rviz, out, sort_keys=False)
            rviz_config = Path(out.name)
        cleanup.append(OpaqueFunction(function=lambda _: rviz_config.unlink(missing_ok=True)))

    # 启动顺序由 lifecycle 保证：mapping_sensors 先确认定位，再激活 Nav2。
    actions = [
        RegisterEventHandler(OnShutdown(on_shutdown=cleanup)),
        *simulation,
        ExecuteProcess(cmd=[sys.executable, str(workspace / 'mapping_sensors.py'), '--ros-args',
                            '-p', 'use_sim_time:=true', '-p', 'guard_navigation:=true',
                            '-p', f'auto_localize:={str(auto_localize).lower()}',
                            '-p', f'navigation_enabled:={str(not run_pick).lower()}'], output='screen'),
        Node(package='nav2_map_server', executable='map_server', name='husky_map_server', output='screen',
             parameters=[{'yaml_filename': str(saved_map), 'frame_id': 'learning_map',
                          'topic_name': '/map', 'use_sim_time': True}]),
        Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen',
             parameters=[str(params), {'use_sim_time': True}]),
        GroupAction(actions=[
            *nav_remaps,
            IncludeLaunchDescription(PythonLaunchDescriptionSource(str(bringup / 'launch/navigation_launch.py')),
                                     launch_arguments={'params_file': str(params), 'autostart': 'false',
                                                       'use_sim_time': 'true', 'use_composition': 'False'}.items()),
        ]),
        # 避免两个渲染程序与控制器首次加载同时争用启动资源。
        TimerAction(period=8.0 if full_sim else 0.0, actions=[
            Node(package='rviz2', executable='rviz2', name='husky_navigation_rviz', output='screen',
                 arguments=['-d', str(rviz_config)], parameters=[{'use_sim_time': True}])]),
    ]
    if run_pick:
        pick = ExecuteProcess(cmd=[sys.executable, str(workspace / 'pick_carton.py'), 'map_pick'], output='screen')

        def on_pick_exit(event, context):
            if event.returncode and not context.is_shutdown:
                return [EmitEvent(event=Shutdown(reason='自主抓放任务失败，关闭本次任务启动的节点。'))]
            return []

        actions.extend([RegisterEventHandler(OnProcessExit(target_action=pick, on_exit=on_pick_exit)), pick])
    if search_room:
        actions.append(ExecuteProcess(cmd=[sys.executable, str(workspace / 'room_search.py')], output='screen'))
    return actions


def generate_launch_description():
    """声明公开启动参数；参数的组合见 launch.sh。"""
    return LaunchDescription([DeclareLaunchArgument('map', default_value='', description='Saved map YAML path'),
                              DeclareLaunchArgument('run_pick', default_value='false', choices=['true', 'false'],
                                                    description='Run the autonomous pick and place mission'),
                              DeclareLaunchArgument('search_room', default_value='false', choices=['true', 'false'],
                                                    description='Search the adjacent room for the marked target'),
                              DeclareLaunchArgument('auto_localize', default_value=LaunchConfiguration('run_pick'),
                                                    choices=['true', 'false'],
                                                    description='Initialize AMCL globally using the saved map and lidar'),
                              DeclareLaunchArgument('full_sim', default_value='false', choices=['true', 'false'],
                                                    description='Launch a fresh Gazebo and MoveIt for this mission'),
                              OpaqueFunction(function=start_navigation)])
