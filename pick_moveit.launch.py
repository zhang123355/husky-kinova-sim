"""Plan with the same fingertip collision geometry used by the training world."""
from pathlib import Path
from xml.etree import ElementTree as ET

from clearpath_config.clearpath_config import ClearpathConfig
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def planning_description(setup, namespace):
    setup = setup.resolve()
    document = xacro.process_file(str(setup / 'robot.urdf.xacro'),
                                  mappings={'is_sim': 'true', 'namespace': namespace})
    robot = ET.fromstring(document.toxml())
    for side in ('left', 'right'):
        pad_name = f'arm_0_gripper_{side}_carton_pad'
        pad = robot.find(f'link[@name="{pad_name}"]')
        mount = robot.find(f'joint[@name="{pad_name}_mount"]')
        parent = mount.find('parent').get('link')
        finger = robot.find(f'link[@name="{parent}"]')
        collision = pad.find('collision')
        # Match Gazebo's fixed-joint reduction so the pad and tip are one collision link.
        ET.SubElement(collision, 'origin', mount.find('origin').attrib)
        finger.append(collision)
        robot.remove(pad)
        robot.remove(mount)
        robot.remove(robot.find(f'gazebo[@reference="{pad_name}"]'))
    return ET.tostring(robot, encoding='unicode')


def start_moveit(context):
    setup = Path(LaunchConfiguration('moveit_setup_path').perform(context))
    namespace = ClearpathConfig(str(setup / 'robot.yaml')).get_namespace()
    semantic_robot = ET.fromstring(xacro.process_file(str(setup / 'robot.srdf')).toxml())
    for first, second in [('room_wrist_camera', 'arm_0_end_effector_link'),
                          ('room_camera_bracket', 'arm_0_end_effector_link'),
                          ('room_wrist_camera', 'room_camera_bracket')]:
        # 刚性安装组件之间允许固定连接接触，其余机械臂碰撞仍正常检查。
        ET.SubElement(semantic_robot, 'disable_collisions', link1=first, link2=second, reason='Adjacent')
    semantic = ET.tostring(semantic_robot, encoding='unicode')
    return [Node(
        package='moveit_ros_move_group', executable='move_group', output='log', namespace=namespace,
        parameters=[str(setup / 'manipulators/config/moveit.yaml'), {
            'robot_description': planning_description(setup, namespace),
            'robot_description_semantic': semantic,
            # Sample intermediate states closely enough to catch the thin workbench divider.
            '_ompl.arm_0.longest_valid_segment_fraction': 0.002,
            'use_sim_time': True,
        }],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static'),
                    ('joint_states', 'platform/joint_states')],
    )]


def generate_launch_description():
    setup = Path(__file__).resolve().parent / 'clearpath'
    return LaunchDescription([DeclareLaunchArgument('moveit_setup_path', default_value=str(setup)),
                              OpaqueFunction(function=start_moveit)])
