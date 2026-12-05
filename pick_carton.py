"""绿箱和黄块的完整自主抓放任务。

任务顺序：
1. 检查里程计、雷达、RGB-D、MoveIt、机械臂和夹爪反馈。
2. 识别取料台、放置孔、货架及局部障碍，为工位生成多个停车候选。
3. Nav2 负责长距离到工位附近，base_navigation.py 负责最后进站和精停。
4. 侧抓绿箱，抬起后放到放置孔；再抓黄块，收到运输位后运到货架中层。
5. 每次规划/感知失败都先倒车退回可规划区，刷新观测并换停车位。
6. map_pick 模式会记录启动位姿，完成任务后返回原位。

三种模式：pick 使用 Gazebo 位姿反馈；sense_pick 使用实时感知；
map_pick 在 sense_pick 基础上加入 AMCL/Nav2 和返回起点。
"""

from argparse import ArgumentParser
from collections import deque
from itertools import product
import math
from pathlib import Path
import time
from xml.etree import ElementTree

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from control_msgs.msg import JointTolerance
from geometry_msgs.msg import Pose, PoseStamped, Twist
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import AllowedCollisionEntry, AttachedCollisionObject, CollisionObject, Constraints
from moveit_msgs.msg import JointConstraint, MoveItErrorCodes, PlanningScene, PlanningSceneComponents, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPlanningScene, GetPositionIK, GetStateValidity
import numpy as np
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import Contacts
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener

from base_navigation import DOCK_ENTRY_OFFSET, DOCK_STOP_X, NAV_HANDOFF_TOLERANCE, ROUTE_PADDING, STAGING, TURN_CLEARANCE
from base_navigation import DockAdvanceBlocked, DockFrame, DockPoseBlocked, DockReachUnavailable, DockStartBlocked
from base_navigation import DockUnavailable
from base_navigation import can_join_dock, clear_segment, dock_command, dock_heading, dock_rotation_clear
from base_navigation import dock_pose_acceptable, heading_error
from base_navigation import DockRoute, connector_heading
from base_navigation import choose_dock, grid_route, plan_dock_exit, plan_route, reverse_segment_clear, staging_candidates
from base_navigation import track_waypoint, turn_space_maneuver
from mapping_sensors import MAP_FRAME, NAV_DRIVE_SERVICE, NAV_READY_QOS, NAV_READY_TOPIC, ODOM_FRAME
from workcell_perception import RGBD_TOPIC, SCAN_TOPIC, WorkcellPerception, camera_observation_flange, camera_look_at_flange, compose, relative, sdf_pose, stamp_seconds, yaw_of


NAMESPACE = '/a200_0000'
POSE_TOPIC = '/husky_pick/poses'
JOINT_STATE_TOPIC = NAMESPACE + '/platform/joint_states'
MODEL = 'a200_0000/robot'
GROUP = 'arm_0'
BASE = 'base_link'
FLANGE = 'arm_0_end_effector_link'
CARTON = 'pick_carton'
YELLOW = 'yellow_carton'
PLACEMENT_TABLE = 'placement_table'
SCENE = Path(__file__).resolve().parent / 'worlds/husky_training.sdf'
ROBOT_SEMANTICS = SCENE.parent.parent / 'clearpath/robot.srdf'
ARM_JOINTS = tuple(f'arm_0_joint_{i}' for i in range(1, 7))
GRIPPER_JOINT = 'arm_0_gripper_right_finger_bottom_joint'
FINGERTIPS = tuple(f'arm_0_gripper_{side}_finger_dist_link' for side in ('left', 'right'))
CONTACT_PADS = tuple(f'arm_0_gripper_{side}_carton_pad' for side in ('left', 'right'))
REQUIRED_FRAMES = (MODEL, BASE, FLANGE, CARTON, YELLOW, PLACEMENT_TABLE)
REQUIRED_JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)
# IK seed for the commissioned workbench, in front of the green carton.
APPROACH_SEED = (0.239, -0.500, 2.266, 1.827, -1.206, -1.664)
PAD_REACH = 0.156  # Tool Z at the inner contact region of the simulated pads.
GRIP_CLOSE_ANGLE = 0.50
GRIP_CONTACT_PRELOAD = .040
GREEN_CARTON_CONTACT_PRELOAD = .060
GRIP_VERTICAL_OFFSET = .012  # 原生指尖和指垫在小绿箱落到孔底时仍高于孔沿。
LIFT = 0.090
POCKET_FLOOR = f'husky_workcell_{PLACEMENT_TABLE}_pocket_floor'
RACK_SHELF = 'husky_workcell_rack_middle_shelf'
BENCH_TOP = 'husky_workcell_workbench_top'
PICK_SUPPORT = 'husky_workcell_carton_support_support'
ITEM_LABELS = {CARTON: '绿色纸箱', YELLOW: '黄色方块'}
PICK_STATION_FIXTURES = {'workbench', PLACEMENT_TABLE}
RETURN_POSITION_TOLERANCE = .10
RETURN_YAW_TOLERANCE = math.radians(5.)


class ArmPlanUnavailable(RuntimeError):
    pass


class IncompleteCartesianPath(ArmPlanUnavailable):
    pass


class NoCollisionFreeIK(ArmPlanUnavailable):
    pass


class PregraspUnavailable(ArmPlanUnavailable):
    pass


class LidarDataStale(RuntimeError):
    pass


class TransportFeedbackStale(RuntimeError):
    pass


class LidarMotionBlocked(RuntimeError):
    def __init__(self, message, point=None):
        super().__init__(message)
        self.point = point


class DockEntryBlocked(LidarMotionBlocked):
    pass


class NavHandoffAborted(RuntimeError):
    def __init__(self, message, target):
        super().__init__(message)
        self.target = target


class NavHandoffDrift(NavHandoffAborted):
    pass


def handoff_projection_error(target, map_goal, departure, current):
    shifted, _ = relative(current, (map_goal, Rotation.identity()))
    heading_shift = (departure[1].inv() * current[1]).magnitude()
    return math.dist(shifted[:2], target), heading_shift


def pose_message(pose):
    message = Pose()
    message.position.x, message.position.y, message.position.z = map(float, pose[0])
    (message.orientation.x, message.orientation.y, message.orientation.z,
     message.orientation.w) = map(float, pose[1].as_quat())
    return message


def side_grasp_pose(pose):
    center, rotation = pose
    tool = Rotation.from_euler('ZY', [yaw_of(rotation), math.pi / 2])
    return center - PAD_REACH * tool.apply([0., 0., 1.]) + [0., 0., GRIP_VERTICAL_OFFSET], tool


def read_workcell(*, include_nominal=True):
    """Use the same collision boxes in MoveIt that Gazebo uses at the bench."""
    fixtures, items = {}, {}
    world = ElementTree.parse(SCENE).find('world')
    for model in world.findall('model'):
        model_name = model.attrib['name']
        model_pose = sdf_pose(model) if include_nominal and model_name in ITEM_LABELS else None
        for link in model.findall('link'):
            link_pose = sdf_pose(link)
            for collision in link.findall('collision'):
                size = collision.findtext('geometry/box/size')
                if size is not None:
                    dims = [float(value) for value in size.split()]
                    if model_name in ITEM_LABELS:
                        items[model_name] = model_pose, dims
                    else:
                        name = f"husky_workcell_{model_name}_{collision.attrib['name']}"
                        fixtures.setdefault(model_name, []).append((name, dims, compose(link_pose, sdf_pose(collision))))
    return fixtures, items


def collision_box(name, dimensions, pose, frame=BASE):
    message = CollisionObject(id=name, operation=CollisionObject.ADD)
    message.header.frame_id = frame
    message.pose.orientation.w = 1.0
    message.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=dimensions)]
    message.primitive_poses = [pose_message(pose)]
    return message


def carton_bounds_in_frame(frame, carton, dimensions):
    center, rotation = relative(frame, carton)
    corners = np.array(list(product(*[(-size / 2, size / 2) for size in dimensions])))
    corners = center + rotation.apply(corners)
    return np.max(np.abs(corners[:, :2]), axis=0), np.min(corners[:, 2])


class CartonPick(Node):
    """抓放状态机，同时管理底盘、感知、MoveIt、夹爪和 Gazebo 验收反馈。"""
    def __init__(self, *, sensor_mode=False, map_navigation=False, marker_images=True):
        super().__init__('husky_carton_pick', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.scene_time = self.joint_time = 0.0
        self.joint_sim_time = None
        self.pose_frames = self.joint_names = None
        self.poses = {}
        self.joint_state = None
        self.contacts = {}
        self.floor_contact = -math.inf
        self.placement_check = None
        self.placement_feedback = None
        self.grasp_reference = None
        self.grasp_feedback = None
        self.item = CARTON
        self.support_contact = (PLACEMENT_TABLE, 'pocket_floor')
        self.base_start = None
        self.base_motion = None
        self.base_forward_speed = 0.0
        self.base_motion_time = 0.0
        self.base_pose_sim_time = self.base_motion_sim_time = None
        self.active_goal = None
        self.grip_goal = None
        self.grip_result = None
        self.picked = False
        self.target_removed = False
        self.carton_attached = False
        self.map_navigation = map_navigation
        self.start_odom_pose = None
        self.perception = WorkcellPerception(SCENE, FLANGE) if sensor_mode else None
        self.sensor_grip = None
        self.grip_observed = -math.inf
        self.flange_history = deque(maxlen=100)
        self.fixtures, self.items = read_workcell(include_nominal=not sensor_mode)
        self.required_frames = {BASE, FLANGE} if sensor_mode else set(REQUIRED_FRAMES) | self.fixtures.keys()
        self.boxes = []
        self.base_cmd = self.create_publisher(Twist, NAMESPACE + '/cmd_vel', 10)
        self.create_subscription(Odometry, NAMESPACE + '/platform/odom', self.on_odom,
                                 qos_profile_sensor_data)
        if self.perception is None:
            self.create_subscription(TFMessage, POSE_TOPIC, self.on_poses, qos_profile_sensor_data)
        else:
            latest_image = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(TFMessage, POSE_TOPIC, self.on_validation_feedback, latest_image)
            self.create_subscription(LaserScan, SCAN_TOPIC, self.perception.on_scan, qos_profile_sensor_data)
            if marker_images:
                self.create_subscription(CameraInfo, RGBD_TOPIC + '/camera_info', self.perception.on_info,
                                         qos_profile_sensor_data)
                self.create_subscription(Image, RGBD_TOPIC + '/image',
                                         lambda message: self.on_sensor_image(message, depth=False), latest_image)
                self.create_subscription(Image, RGBD_TOPIC + '/depth_image',
                                         lambda message: self.on_sensor_image(message, depth=True), latest_image)
        self.create_subscription(Contacts, '/husky_pick/carton_contacts', self.on_contacts,
                                 qos_profile_sensor_data)
        self.create_subscription(Contacts, '/husky_pick/yellow_contacts', self.on_contacts,
                                 qos_profile_sensor_data)
        self.create_subscription(JointState, JOINT_STATE_TOPIC, self.on_joints,
                                 qos_profile_sensor_data)
        self.scene_client = self.create_client(ApplyPlanningScene, NAMESPACE + '/apply_planning_scene')
        self.get_scene_client = self.create_client(GetPlanningScene, NAMESPACE + '/get_planning_scene')
        self.ik_client = self.create_client(GetPositionIK, NAMESPACE + '/compute_ik')
        self.cartesian_client = self.create_client(GetCartesianPath, NAMESPACE + '/compute_cartesian_path')
        self.state_validity = self.create_client(GetStateValidity, NAMESPACE + '/check_state_validity')
        self.move_group = ActionClient(self, MoveGroup, NAMESPACE + '/move_action')
        self.execute = ActionClient(self, ExecuteTrajectory, NAMESPACE + '/execute_trajectory')
        self.arm = ActionClient(self, FollowJointTrajectory,
                                NAMESPACE + '/arm_0_joint_trajectory_controller/follow_joint_trajectory')
        self.gripper = ActionClient(self, GripperCommand, NAMESPACE + '/arm_0_gripper_controller/gripper_cmd')
        if map_navigation:
            from nav2_msgs.action import ComputePathToPose, NavigateToPose

            self.nav_action = NavigateToPose
            self.navigator = ActionClient(self, NavigateToPose, '/husky_pick/navigate_to_pose')
            self.nav_path_action = ComputePathToPose
            self.nav_planner = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')
            self.nav_drive = self.create_client(SetBool, NAV_DRIVE_SERVICE)
            self.nav_ready = None
            self.create_subscription(Bool, NAV_READY_TOPIC, self.on_nav_ready, NAV_READY_QOS)
            self.map_tf = Buffer(node=self)
            self.map_listener = TransformListener(self.map_tf, self)

    def on_nav_ready(self, message):
        self.nav_ready = message.data

    def wait_for_navigation(self):
        self.get_logger().info('正在等待 AMCL 初始定位和 Nav2 激活。')
        self.wait_for(lambda: self.nav_ready is not None, 120.0,
                      '等待定位和导航启动结果超时，请查看 husky_mapping_sensors 的日志。')
        if not self.nav_ready:
            raise RuntimeError('定位或 Nav2 激活失败，请查看 husky_mapping_sensors 的日志。')
        self.get_logger().info('定位稳定且 Nav2 已激活，正在连接抓放专用动作。')
        self.wait_for(lambda: (self.navigator.server_is_ready() and self.nav_planner.server_is_ready()
                               and self.nav_drive.service_is_ready()
                               and self.map_tf.can_transform(MAP_FRAME, ODOM_FRAME, rclpy.time.Time())),
                      20.0, 'Nav2 已激活，但抓放专用动作、底盘控制服务或地图坐标变换未就绪。')

    def on_poses(self, message):
        self.pose_frames = set()
        poses = {}
        for entry in message.transforms:
            name = entry.child_frame_id
            self.pose_frames.add(name)
            # Gazebo lists models before links. The rack's model and link share a name.
            if name not in self.required_frames or name in poses:
                continue
            position = entry.transform.translation
            q = entry.transform.rotation
            poses[name] = np.array([position.x, position.y, position.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])
        if self.required_frames <= poses.keys():
            poses[BASE] = compose(poses[MODEL], poses[BASE])
            poses[FLANGE] = compose(poses[MODEL], poses[FLANGE])
            self.poses = poses
            self.scene_time = time.monotonic()
            self.base_pose_sim_time = self.get_clock().now().nanoseconds / 1e9

    def on_contacts(self, message):
        received = time.monotonic()
        simulated = self.get_clock().now().nanoseconds / 1e9
        for contact in message.contacts:
            pair = contact.collision1.name.split('::'), contact.collision2.name.split('::')
            for carton, other in (pair, pair[::-1]):
                if self.item not in carton:
                    continue
                if all(part in other for part in self.support_contact):
                    self.floor_contact = simulated
                if MODEL in other:
                    for fingertip, pad in zip(FINGERTIPS, CONTACT_PADS):
                        if fingertip in other and any(pad in part for part in other):
                            self.contacts[fingertip] = received, simulated

    def on_validation_feedback(self, message):
        tracking = self.sensor_grip is not None
        if self.placement_check is None and not tracking:
            return
        names = {self.item, MODEL, FLANGE} if tracking else set()
        if self.placement_check is not None:
            item, fixture, local_surface = self.placement_check
            names.update((item, fixture, MODEL, BASE))
        observed = {}
        for pose in message.transforms:
            if pose.child_frame_id not in names or pose.child_frame_id in observed:
                continue
            p, q = pose.transform.translation, pose.transform.rotation
            observed[pose.child_frame_id] = (np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w]))
        now = self.get_clock().now().nanoseconds / 1e9
        if tracking and {self.item, MODEL, FLANGE} <= observed.keys():
            flange = compose(observed[MODEL], observed[FLANGE])
            grip = relative(flange, observed[self.item])
            if self.grasp_reference is None:
                self.grasp_reference = grip
            self.grasp_feedback = now, grip
        if self.placement_check is not None and {item, fixture} <= observed.keys():
            surface = compose(observed[fixture], local_surface)
            base_pose = None
            if {MODEL, BASE} <= observed.keys():
                base = compose(observed[MODEL], observed[BASE])
                base_pose = relative(base, observed[item])
            self.placement_feedback = now, relative(surface, observed[item]), base_pose

    def on_joints(self, message):
        self.joint_names = set(message.name[:len(message.position)])
        if all(name in self.joint_names for name in REQUIRED_JOINTS):
            self.joint_state = message
            self.joint_time = time.monotonic()
            self.joint_sim_time = self.get_clock().now().nanoseconds / 1e9
            if self.perception is not None:
                self.perception.on_joints(message)
                local = self.perception.flange.pose(dict(zip(message.name, message.position)))
                self.flange_history.append((stamp_seconds(message.header.stamp), local))

    def on_odom(self, message):
        twist = message.twist.twist
        self.base_forward_speed = twist.linear.x
        self.base_motion = math.hypot(twist.linear.x, twist.linear.y), abs(twist.angular.z)
        self.base_motion_sim_time = self.get_clock().now().nanoseconds / 1e9
        self.base_motion_time = time.monotonic()
        if self.perception is not None:
            self.perception.on_odom(message)
            if self.map_navigation and self.start_odom_pose is None:
                self.start_odom_pose = self.perception.odometry[-1][1]
            if self.flange_history:
                self.scene_time = self.base_motion_time
                self.base_pose_sim_time = self.base_motion_sim_time
                self.sync_sensor_poses()

    def on_sensor_image(self, message, *, depth):
        # In map mode the dock stays in raw wheel odometry, as does Nav2's odom frame.
        self.perception.on_image(message, depth=depth,
                                 localize=self.base_start is None and not self.map_navigation)
        if self.perception.odometry and self.flange_history:
            self.sync_sensor_poses()

    def sync_sensor_poses(self):
        vision = self.perception
        base = vision.base()
        self.poses.update(vision.fixtures)
        self.poses.update(vision.objects)
        self.poses[BASE] = base
        self.poses[FLANGE] = compose(base, self.flange_history[-1][1])
        if self.sensor_grip is not None:
            stamp, observed = vision.object_observations.get(self.item, (-math.inf, None))
            if stamp > self.grip_observed:
                self.grip_observed = stamp
                joint_stamp, flange = min(self.flange_history, key=lambda frame: abs(stamp - frame[0]))
                if abs(stamp - joint_stamp) < .10:
                    measured = relative(flange, observed)
                    previous = self.sensor_grip
                    blend = previous[1].inv() * measured[1]
                    self.sensor_grip = (.6 * previous[0] + .4 * measured[0],
                                        previous[1] * Rotation.from_rotvec(.4 * blend.as_rotvec()))
            self.poses[self.item] = compose(self.poses[FLANGE], self.sensor_grip)
        self.pose_frames = set(self.poses)

    def send_base_speed(self, linear=0.0, angular=0.0, *, creep=False):
        command = Twist()
        if self.perception is not None and (linear or angular):
            now = self.get_clock().now().nanoseconds / 1e9
            age = now - self.perception.scan_stamp
            if not -.04 <= age < .45:
                self.base_cmd.publish(command)
                raise LidarDataStale(f'雷达扫描时间差 {age:+.3f} 秒，底盘已停车。')
            for scale in ((1., .5, .25) if creep else (1.,)):
                blocker = self.perception.motion_blocker(scale * linear, scale * angular)
                if blocker is None:
                    linear, angular = scale * linear, scale * angular
                    break
            else:
                self.base_cmd.publish(command)
                x, y = blocker
                raise LidarMotionBlocked(f'雷达检测到车体前向 {x:+.3f} m、侧向 {y:+.3f} m 的障碍，底盘已停车。',
                                         blocker)
        command.linear.x, command.angular.z = float(linear), float(angular)
        self.base_cmd.publish(command)
        return linear, angular

    def base_feedback_ready(self):
        now = self.get_clock().now().nanoseconds / 1e9
        return now > 0.0 and all(stamp is not None and 0.0 <= now - stamp < 0.8
                                 for stamp in (self.base_pose_sim_time, self.base_motion_sim_time))

    def wait_for_base_feedback(self, *, require_arm=False):
        # The executor cannot consume feedback during the synchronous route search.
        received_after = time.monotonic()
        last_scan = self.perception.scan_stamp if self.perception is not None else None
        self.send_base_speed()

        def ready():
            if (min(self.scene_time, self.base_motion_time) <= received_after or not self.base_feedback_ready()
                    or not self.base_cmd.get_subscription_count()):
                return False
            if require_arm and (self.joint_time <= received_after
                                or not self.fresh_sim_feedback(self.joint_sim_time, self.joint_time)):
                return False
            if last_scan is None:
                return True
            stamp = self.perception.scan_stamp
            now = self.get_clock().now().nanoseconds / 1e9
            return stamp > last_scan and -.04 <= now - stamp < .45

        feedback = '底盘、雷达或机械臂反馈' if require_arm else '底盘反馈或雷达扫描'
        self.wait_for(ready, 8.0, f'等待新的{feedback}超时，已停车。')

    def wait_for_base_motion(self, condition, timeout, message, *, timeout_error=RuntimeError):
        stale_since = None

        def step():
            nonlocal stale_since
            try:
                finished = condition()
            except (LidarDataStale, TransportFeedbackStale) as exc:
                self.send_base_speed()
                now = time.monotonic()
                if stale_since is None:
                    stale_since = now
                    self.get_logger().warning(f'{exc} 等待新反馈。')
                if now - stale_since >= 1.2:
                    raise type(exc)(f'{exc} 等待新反馈超时。') from exc
                return False
            stale_since = None
            return finished

        self.wait_for(step, timeout, message, simulated=True, timeout_error=timeout_error)

    def measured_base(self):
        if not self.base_feedback_ready():
            raise RuntimeError('底盘反馈中断，已停车。')
        position, rotation = self.poses[BASE]
        forward = rotation.apply([1, 0, 0])
        return position[:2], math.atan2(forward[1], forward[0])

    def update_workcell_geometry(self):
        self.boxes = [(name, dimensions, compose(self.poses[fixture], pose))
                      for fixture, boxes in self.fixtures.items() if fixture in self.poses
                      for name, dimensions, pose in boxes]

    def navigation_boxes(self):
        if self.perception is None:
            return self.boxes
        max_age = 5.0 if self.map_navigation else 90.0
        return [*self.boxes, *self.perception.laser_boxes(self.boxes, max_age=max_age,
                                                         merge_clusters=not self.map_navigation)]

    def work_surface(self, name):
        return next((size, pose) for key, size, pose in self.boxes if key == name)

    def select_workcell_dock(self, *, behind_rack=False, for_pocket=False, use_map=False, previous_handoffs=(),
                             extra_obstacles=(), rejected_stops=(), pick_item=None):
        """
        从工位可操作一侧采样多个停车位。

        候选依次经过机械臂可达、车体占用、旋转空间、进站通道和
        交接路线检查，最后按行走距离和工作误差排序。
        """
        self.wait_for_base_feedback()
        self.update_workcell_geometry()
        size, (center, rotation) = self.work_surface(RACK_SHELF if behind_rack else BENCH_TOP)
        normal = rotation.apply([1, 0, 0])[:2]
        normal /= np.linalg.norm(normal)
        outward = normal if behind_rack else -normal
        edge = center[:2] + outward * size[0] / 2
        preferred = ()
        bench_reference = None
        seen = []
        if behind_rack:
            points = [center[:2] + 0.07 * normal]
        elif for_pocket:
            _, (floor_center, _) = self.work_surface(POCKET_FLOOR)
            tangent = np.array([-normal[1], normal[0]])
            edge += tangent * np.dot(floor_center[:2] - edge, tangent)
            points = [floor_center[:2]]
        else:
            tangent = np.array([-normal[1], normal[0]])
            pocket = self.poses[PLACEMENT_TABLE][0][:2]
            now = self.get_clock().now().nanoseconds / 1e9
            bench_top = compose((center, rotation), (np.array([0., 0., size[2] / 2]), Rotation.identity()))
            for name in ITEM_LABELS if pick_item is None else (pick_item,):
                pose = (self.poses.get(name) if self.perception is None
                        else self.verified_pick_pose(name, now - 1.5, now))
                if pose is None:
                    continue
                reach, bottom = carton_bounds_in_frame(bench_top, pose, self.items[name][1])
                if np.all(reach <= np.asarray(size[:2]) / 2 + .025) and -.025 <= bottom <= .13:
                    seen.append(pose[0][:2])
            bench_reference = center[:2] - .25 * size[0] * normal
            reference = np.mean(seen, axis=0) if seen else center[:2]
            edge += tangent * np.dot(reference - edge, tangent)
            points = seen or [bench_reference]
            if pick_item is None:
                preferred = (pocket,)
        start, yaw = self.measured_base()
        # Nav2 checks the map and live laser for travel. Fresh local cells are used for final docking.
        boxes = [*(self.boxes if use_map else self.navigation_boxes()), *extra_obstacles]
        options = dict(use_map=use_map, previous_handoffs=previous_handoffs,
                       wide_lateral=bool(for_pocket or pick_item or extra_obstacles or rejected_stops),
                       rejected_stops=rejected_stops, preferred_points=preferred,
                       require_turn_exit=for_pocket)
        try:
            frame = choose_dock(start, yaw, outward, edge, points, boxes, 0.04 if behind_rack else 0.027, **options)
        except DockReachUnavailable:
            if bench_reference is None or not seen:
                raise
            self.get_logger().warning('当前物块观测无法用于筛选取料位，先到取料台前重新测量。')
            edge = center[:2] + outward * size[0] / 2
            frame = choose_dock(start, yaw, outward, edge, [bench_reference], boxes, 0.027, **options)
        x, y = frame.world((DOCK_STOP_X, 0.))
        destination = '孔位放置' if for_pocket else '工位'
        self.get_logger().info(f'根据实测位姿选中{destination}停靠点 ({x:.3f}, {y:.3f}) m，'
                               f'朝向 {math.degrees(frame.yaw):+.1f}°。')
        return frame

    def map_from_odom(self):
        try:
            transform = self.map_tf.lookup_transform(MAP_FRAME, ODOM_FRAME, rclpy.time.Time()).transform
        except TransformException as exc:
            raise RuntimeError('AMCL 地图定位不可用，请检查 RViz 中的定位。') from exc
        offset, turn = transform.translation, transform.rotation
        return (np.array([offset.x, offset.y, offset.z]),
                Rotation.from_quat([turn.x, turn.y, turn.z, turn.w]))

    def map_goal(self, position, yaw, transform):
        pose = compose(transform, (np.array([*position, 0.]), Rotation.from_euler('z', yaw)))
        goal = self.nav_action.Goal()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose = pose_message(pose)
        return goal

    def set_nav_drive(self, enabled):
        request = SetBool.Request(data=enabled)
        response = self.wait_future(self.nav_drive.call_async(request), 3.0, '等待底盘控制权切换超时。')
        if not response.success:
            raise RuntimeError(f'底盘控制权切换失败。{response.message}')

    def select_reachable_handoff(self, frame, start, *, behind_rack, guard, previous_handoffs):
        previous = tuple(frame.local(point) for point in previous_handoffs)
        fixture_obstacles = frame.obstacles(self.boxes)
        approaches = staging_candidates(start, fixture_obstacles, previous=previous)
        if not approaches:
            raise DockUnavailable('工位附近没有满足进站几何的候选交接点。')
        if np.array_equal(approaches[0], start):
            return None
        if previous_handoffs:
            # Prefer fresh laser clearance after a failed local handoff.
            local = frame.obstacles(self.navigation_boxes())
            approaches.sort(key=lambda point: not clear_segment(point, point, local))
        fixture = 'rack' if behind_rack else 'workbench'
        for approach in approaches:
            target = frame.world(approach)
            toward_fixture = self.poses[fixture][0][:2] - target
            goal_yaw = math.atan2(toward_fixture[1], toward_fixture[0])
            transform = self.map_from_odom()
            goal = self.map_goal(target, goal_yaw, transform)
            probe = self.nav_path_action.Goal(goal=goal.pose, planner_id='GridBased', use_start=False)
            response = self.send_goal(self.nav_planner, probe, '试算 Nav2 交接路线', timeout=12.0,
                                      simulated=True, guard=guard)
            point = goal.pose.pose.position
            if response.status == GoalStatus.STATUS_SUCCEEDED and response.result.path.poses:
                endpoint = response.result.path.poses[-1].pose.position
                if math.hypot(endpoint.x - point.x, endpoint.y - point.y) <= NAV_HANDOFF_TOLERANCE:
                    end_odom = relative(transform,
                                        (np.array([endpoint.x, endpoint.y, endpoint.z]), Rotation.identity()))[0]
                    local_endpoint = frame.local(end_odom[:2])
                    turn_margin = (TURN_CLEARANCE + .035 + NAV_HANDOFF_TOLERANCE,) * 2
                    if not clear_segment(local_endpoint, local_endpoint, fixture_obstacles, turn_margin):
                        self.get_logger().info(f'交接点 ({point.x:.2f}, {point.y:.2f}) 的转向余量不足，跳过。')
                        continue
                    try:
                        plan_route(local_endpoint, fixture_obstacles, heading_error(goal_yaw, frame.yaw))
                    except RuntimeError as exc:
                        self.get_logger().info(f'交接点 ({point.x:.2f}, {point.y:.2f}) 接不上精停：{exc}')
                        continue
                    return target, goal, transform
            if response.status == GoalStatus.STATUS_CANCELED:
                raise RuntimeError('Nav2 试算被取消，已停止抓放。')
            self.get_logger().info(f'交接点 ({point.x:.2f}, {point.y:.2f}) 无可用地图路线，检查下一候选。')
        raise DockUnavailable(f'Nav2 试算的 {len(approaches)} 个交接点都没有可用地图路线。')

    def navigate_near_dock(self, frame, *, behind_rack, guard, previous_handoffs):
        """Nav2 驶到工位附近交接点，失败时换下一个可达交接点。"""
        position, yaw = self.measured_base()
        start = frame.local(position)
        if not previous_handoffs:
            local_yaw = heading_error(yaw, frame.yaw)
            if (dock_pose_acceptable(start, local_yaw)
                    or can_join_dock(start, local_yaw, frame.obstacles(self.navigation_boxes()))):
                return None
        self.wait_for_base_feedback(require_arm=guard is not None)
        selected = self.select_reachable_handoff(frame, start, behind_rack=behind_rack, guard=guard,
                                                  previous_handoffs=previous_handoffs)
        if selected is None:
            return None
        target, goal, transform = selected
        if guard is not None:
            self.wait_for_base_feedback(require_arm=True)
        destination = '货架后侧' if behind_rack else '取料台'
        p = goal.pose.pose.position
        map_point = np.array([p.x, p.y, p.z])
        bad_since = None
        motion_sample = None

        def check_projection(*, final=False):
            nonlocal bad_since, motion_sample
            if guard is not None:
                guard()
            now = self.get_clock().now().nanoseconds / 1e9
            if not final and self.active_goal is not None and self.base_feedback_ready():
                position, yaw = self.measured_base()
                # 在交接点附近持续原地等待通常意味着局部控制被雷达挡住。
                # 提前交还上层重选候选，保留雷达和碰撞门限。
                if (motion_sample is None or math.dist(position, target) > .45
                        or math.dist(position, motion_sample[0]) > .04
                        or abs(heading_error(yaw, motion_sample[1])) > .12):
                    motion_sample = position.copy(), yaw, now
                elif now - motion_sample[2] > 8.:
                    raise NavHandoffAborted(f'{destination}交接点附近持续无进展。', target)
            shift, turn = handoff_projection_error(target, map_point, transform, self.map_from_odom())
            if shift <= .20 and turn <= math.radians(12):
                bad_since = None
                return
            if bad_since is None:
                bad_since = now
            if final or now - bad_since >= .5:
                raise NavHandoffDrift(f'{destination}交接预测已失效，目标投影变化 '
                                      f'{100 * shift:.1f} cm，朝向修正 {math.degrees(turn):.1f}°。', target)

        self.get_logger().info(f'Nav2 前往{destination}附近，地图目标 ({p.x:.2f}, {p.y:.2f}) m。')
        try:
            check_projection(final=True)
            self.set_nav_drive(True)
            response = self.send_goal(self.navigator, goal, f'Nav2 前往{destination}', timeout=180.0,
                                      simulated=True, guard=check_projection)
            if response.status == GoalStatus.STATUS_ABORTED:
                raise NavHandoffAborted(f'Nav2 未到达{destination}的当前交接点。', target)
            if response.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f'Nav2 未到达{destination}附近，动作状态 {response.status}。')
            check_projection(final=True)
        finally:
            self.set_nav_drive(False)
        self.wait_for_base_feedback(require_arm=guard is not None)
        check_projection(final=True)
        reached, _ = self.measured_base()
        projected = relative(self.map_from_odom(), (np.array([p.x, p.y, p.z]), Rotation.identity()))[0][:2]
        self.get_logger().info(f'Nav2 已到达{destination}附近，按最新定位距目标 '
                               f'{100 * math.dist(reached, projected):.1f} cm，'
                               f'交接目标的里程计投影变化 {100 * math.dist(projected, target):.1f} cm。')
        return target

    def cancel_active_navigation(self):
        handle = self.active_goal
        if handle is not None:
            self.wait_future(handle.cancel_goal_async(), 3.0, 'Nav2 未确认取消，保持停车。')
            self.wait_future(handle.get_result_async(), 5.0, '旧导航动作未结束，保持停车。')
            self.active_goal = None

    def turn_camera_toward(self, yaw, guard, *, tolerance=.05):
        def turn():
            if guard is not None:
                guard()
            _, heading = self.measured_base()
            error = heading_error(yaw, heading)
            if abs(error) < tolerance:
                return True
            self.send_base_speed(angular=float(np.clip(1.5 * error, -.35, .35)))
            return False

        try:
            self.wait_for_base_motion(turn, 12.5, '等待重新对准工位超时。', timeout_error=DockUnavailable)
        except (LidarMotionBlocked, DockUnavailable) as exc:
            self.get_logger().warning(f'重新对准工位时转动受阻。{exc}')
            return False
        finally:
            self.send_base_speed()
        return True

    def search_fixture_viewpoints(self, target, observe, label, *, guard=None):
        origin, yaw = self.measured_base()
        bearing = yaw if target is None else math.atan2(target[1] - origin[1], target[0] - origin[0])
        # Oblique views help with occlusion, and retreat brings high tags back into the frame.
        offsets = ((.42, .95), (.42, -.95), (.42, math.pi), (.50, 0.))
        for distance, offset in offsets:
            angle = bearing + offset
            point = origin + distance * np.array([math.cos(angle), math.sin(angle)])
            if not self.move_to_fixture_viewpoint(point, guard):
                continue
            if observe():
                return True
            position, yaw = self.measured_base()
            look = bearing if target is None else math.atan2(target[1] - position[1], target[0] - position[0])
            frame = DockFrame(position, yaw)
            self.update_workcell_geometry()
            obstacles = frame.obstacles(self.navigation_boxes())
            self.get_logger().info(f'已换观察位置，转向复测{label}。')
            for offset in ((0., .55, -.55) if target is None else (0., .30, -.30)):
                position, yaw = self.measured_base()
                goal = look + offset
                if (dock_rotation_clear(frame.local(position), heading_error(yaw, frame.yaw),
                                        heading_error(goal, frame.yaw), obstacles)
                        and self.turn_camera_toward(goal, guard) and observe()):
                    return True
        return False

    def move_to_fixture_viewpoint(self, point, guard):
        self.wait_for_base_feedback(require_arm=guard is not None)
        self.wait_for(lambda: self.base_feedback_ready() and self.base_motion[0] < .006 and self.base_motion[1] < .025,
                      3., '换观察位置前底盘未停稳。', simulated=True)
        origin, yaw = self.measured_base()
        frame = DockFrame(origin, yaw)
        end = frame.local(point)
        if np.linalg.norm(end) <= .04:
            return False
        direction = math.atan2(end[1], end[0])
        self.update_workcell_geometry()
        obstacles = frame.obstacles(self.navigation_boxes())
        forward = (abs(direction), direction, False)
        reverse_heading = heading_error(direction + math.pi, 0.)
        reverse = (abs(reverse_heading), reverse_heading, True)

        def base_pose():
            if guard is not None:
                guard()
            position, yaw = self.measured_base()
            return frame.local(position), heading_error(yaw, frame.yaw)

        for _, heading, backward in sorted((forward, reverse)):
            position, actual_heading = base_pose()
            if (not dock_rotation_clear(position, actual_heading, heading, obstacles)
                    or not reverse_segment_clear(position, end, direction + math.pi, obstacles)):
                continue
            if not self.turn_camera_toward(frame.yaw + heading, guard, tolerance=.02):
                continue
            try:
                self.wait_for(lambda: self.base_feedback_ready() and self.base_motion[1] < .025,
                              3., '换观察位置前底盘未完成转向。', simulated=True)
                self.translate_dock_leg(base_pose, end, heading, obstacles, backward=backward)
                return True
            except (DockUnavailable, LidarMotionBlocked) as exc:
                self.get_logger().warning(f'观察位置无法安全到达。{exc}')
                return False
            finally:
                self.send_base_speed()
        return False

    def refresh_dock_observations(self, *, behind_rack, guard, cached_fixtures, departure_transform):
        vision = self.perception
        anchor = 'rack' if behind_rack else 'workbench'

        def observe():
            def stationary():
                if guard is not None:
                    guard()
                return (self.base_feedback_ready() and self.base_motion[0] < .012
                        and self.base_motion[1] < .04)

            self.wait_for(stationary, 3.0, '导航交接后底盘未停稳。', simulated=True)
            stopped = self.get_clock().now().nanoseconds / 1e9
            vision.scan_cells.clear()
            fresh = {}

            def refreshed():
                nonlocal fresh
                if guard is not None:
                    guard()
                if vision.scan_grid_stamp >= stopped + .35:
                    fresh = vision.stable_fixture_poses(stopped)
                now = self.get_clock().now().nanoseconds / 1e9
                return anchor in fresh or now - stopped >= 2.0

            self.wait_for(refreshed, 2.5, '停靠观测等待超时。', simulated=True)
            if vision.scan_grid_stamp < stopped + .35:
                raise RuntimeError('交接点没有新的雷达反馈，已停车。')
            return fresh

        fresh = observe()
        if anchor not in fresh:
            estimate = relative(self.map_from_odom(), compose(departure_transform, cached_fixtures[anchor]))
            position, yaw = self.measured_base()
            camera_offset = Rotation.from_euler('z', yaw).apply(vision.camera[0])[:2]
            direction = estimate[0][:2] - position - camera_offset
            bearing = math.atan2(direction[1], direction[0])
            self.get_logger().info(f'从当前朝向未看到 {anchor}，在雷达保护下转向寻找标记。')
            for offset in (0., .35, -.35):
                if not self.turn_camera_toward(bearing + offset, guard):
                    continue
                fresh = observe()
                if anchor in fresh:
                    break
            if anchor not in fresh:
                def observe_anchor():
                    nonlocal fresh
                    fresh = observe()
                    return anchor in fresh

                label = '货架' if behind_rack else '取料台'
                self.get_logger().info(f'原地未取得{label}标记，开始换观察位置。')
                self.search_fixture_viewpoints(estimate[0][:2], observe_anchor, label, guard=guard)
        if anchor not in fresh:
            raise DockUnavailable(f'交接点未取得稳定的 {anchor} 近场观测。')
        arrival_transform = self.map_from_odom()
        error, turn_error, used_visual = vision.reconcile_dock_fixtures(
            cached_fixtures, departure_transform, arrival_transform, fresh, anchor)
        self.poses.update(vision.fixtures)
        self.get_logger().info(f'工位标记复测与地图投影相差 {100 * error:.1f} cm、'
                               f'{math.degrees(turn_error):.1f}°，使用'
                               f'{"工位标记" if used_visual else "地图定位"}统一更新未复测的固定障碍。')
        self.get_logger().info('已刷新工位位姿和局部雷达障碍，开始检查精停路线。')

    def map_workcell_dock(self, *, behind_rack, guard, for_pocket=False, extra_obstacles=(), rejected_stops=(),
                          pick_item=None):
        selection = dict(behind_rack=behind_rack, for_pocket=for_pocket,
                         extra_obstacles=extra_obstacles, rejected_stops=rejected_stops, pick_item=pick_item)
        failed_targets = []
        previous_handoffs = ()
        for attempt in range(3):
            frame = target = None
            try:
                frame = self.select_workcell_dock(use_map=True, previous_handoffs=previous_handoffs, **selection)
                cached_fixtures = self.perception.fixtures.copy()
                departure_transform = self.map_from_odom()
                target = self.navigate_near_dock(frame, behind_rack=behind_rack, guard=guard,
                                                previous_handoffs=previous_handoffs)
                if target is not None:
                    self.refresh_dock_observations(behind_rack=behind_rack, guard=guard,
                                                   cached_fixtures=cached_fixtures,
                                                   departure_transform=departure_transform)
                return self.select_local_workcell_dock(guard, selection)
            except NavHandoffAborted as exc:
                target = exc.target
                self.get_logger().warning(f'{exc} 停车复测工位和雷达障碍。')
                self.cancel_active_navigation()
                self.send_base_speed()
                try:
                    self.refresh_dock_observations(behind_rack=behind_rack, guard=guard,
                                                   cached_fixtures=cached_fixtures,
                                                   departure_transform=departure_transform)
                    frame = self.select_local_workcell_dock(guard, selection)
                except DockUnavailable as local_error:
                    failure = local_error
                else:
                    self.get_logger().info('已重新观测工位，当前位姿可直接接入精停路线。')
                    return frame
            except DockUnavailable as exc:
                failure = exc

            if attempt == 2:
                raise failure
            if target is not None:
                failed_targets.append(target)
            elif frame is not None:
                # A dock with no usable Nav2 approach should not consume every retry.
                stop = frame.world((DOCK_STOP_X, 0.))
                selection['rejected_stops'] = (*selection['rejected_stops'], stop)
            position, _ = self.measured_base()
            previous_handoffs = (position, *failed_targets)
            self.get_logger().warning(f'{failure} 正在改用另一个导航交接点。')

    def approach_workcell(self, *, behind_rack=False, for_pocket=False, guard=None, nearby=False, rejected_stops=(),
                          pick_item=None):
        """长距离导航与近场精停的统一入口，返回最终采用的工位坐标框。"""
        extra_obstacles, rejected_stops = [], list(rejected_stops)
        selection = dict(behind_rack=behind_rack, for_pocket=for_pocket,
                         extra_obstacles=extra_obstacles, rejected_stops=rejected_stops, pick_item=pick_item)

        def select_dock():
            try:
                return self.select_local_workcell_dock(guard, selection)
            except DockUnavailable as exc:
                if not self.map_navigation:
                    raise
                self.get_logger().info(f'局部进站规划需要新观测。{exc}')
                recovered = self.reobserve_for_dock(guard, selection)
                if recovered is not None:
                    return recovered
                return self.map_workcell_dock(guard=guard, **selection)

        frame = (self.map_workcell_dock(guard=guard, **selection) if self.map_navigation and not nearby
                 else select_dock())

        def stopped():
            if guard is not None:
                guard()
            return (self.base_feedback_ready() and self.base_motion[0] < .006
                    and self.base_motion[1] < .025)

        for attempt in range(3):
            try:
                self.drive_to_workcell(frame, behind_rack=behind_rack, guard=guard, extra_obstacles=extra_obstacles)
                return frame
            except (DockAdvanceBlocked, LidarMotionBlocked) as exc:
                self.send_base_speed()
                if attempt == 2:
                    raise
                if isinstance(exc, LidarMotionBlocked):
                    obstacle = self.lidar_hit_box(exc)
                    if obstacle is not None:
                        extra_obstacles.append(obstacle)
                rejected_stops.append(frame.world((DOCK_STOP_X, 0.)))
                self.get_logger().warning(f'{exc} 从当前位姿重新选停靠点并规划。')
                if guard is not None:
                    self.wait_for_base_feedback(require_arm=True)
                self.wait_for(stopped, 3., '进站受阻后底盘未停稳。', simulated=True)
                x, y = frame.local(self.measured_base()[0])
                if STAGING[0] < x <= .025 and abs(y) <= DOCK_ENTRY_OFFSET:
                    self.back_out_to_staging(frame, guard, blocked_boxes=extra_obstacles)
                frame = select_dock()

    def reobserve_for_dock(self, guard, selection):
        vision = self.perception
        name = ('rack' if selection['behind_rack'] else PLACEMENT_TABLE
                if selection['for_pocket'] else 'workbench')
        if name not in vision.fixtures:
            return None
        target = vision.fixtures[name][0][:2]
        found = None

        def observe():
            nonlocal found
            self.wait_for_base_feedback(require_arm=guard is not None)
            self.wait_for(lambda: self.base_feedback_ready() and self.base_motion[0] < .012
                          and self.base_motion[1] < .04,
                          3., '换观察位后底盘未停稳。', simulated=True)
            started = self.get_clock().now().nanoseconds / 1e9
            fresh = {}

            def ready():
                nonlocal fresh
                if guard is not None:
                    guard()
                now = self.get_clock().now().nanoseconds / 1e9
                fresh = vision.stable_fixture_poses(started)
                return (name in fresh and vision.scan_grid_stamp > started + .30) or now - started >= 1.7

            self.wait_for(ready, 2.0, '换位后等待新工位观测超时。', simulated=True)
            if name not in fresh or vision.scan_grid_stamp <= started + .30:
                return False
            vision.fixtures.update(fresh)
            self.poses.update(fresh)
            try:
                found = self.select_workcell_dock(**selection)
            except DockUnavailable:
                return False
            self.get_logger().info('换观察位后已找到进站路线。')
            return True

        self.search_fixture_viewpoints(target, observe, name, guard=guard)
        return found

    def select_local_workcell_dock(self, guard, selection):
        try:
            return self.select_workcell_dock(**selection)
        except DockStartBlocked as exc:
            self.get_logger().warning(f'{exc} 检查能否直行到有转向空间的位置。')
            self.drive_to_turn_space(exc.frame, guard, selection['extra_obstacles'])
        return self.select_workcell_dock(**selection)

    def drive_to_turn_space(self, frame, guard, blocked_boxes):
        extra_obstacles = list(blocked_boxes)
        rejected = []

        def base_pose():
            if guard is not None:
                guard()
            position, yaw = self.measured_base()
            return frame.local(position), heading_error(yaw, frame.yaw)

        def settled():
            base_pose()
            return self.base_motion[0] < .006 and self.base_motion[1] < .025

        for attempt in range(4):
            self.wait_for_base_feedback(require_arm=guard is not None)
            self.wait_for(settled, 3., '移出狭窄起点前底盘未停稳。', simulated=True)
            self.update_workcell_geometry()
            obstacles = frame.obstacles([*self.navigation_boxes(), *extra_obstacles])
            start, yaw = base_pose()
            waypoint, heading, backward = turn_space_maneuver(start, yaw, obstacles, rejected)
            if guard is not None:
                self.wait_for_base_feedback(require_arm=True)
            distance = 100 * math.dist(start, waypoint)
            direction = '倒退' if backward else '前进'
            turn = heading_error(heading, yaw)
            self.get_logger().info(f'调整朝向 {math.degrees(turn):+.1f}°，低速{direction} {distance:.0f} cm，'
                                   '移到可转向的位置。')
            try:
                if abs(turn) > .02:
                    if not self.turn_camera_toward(frame.yaw + heading, guard, tolerance=.02):
                        raise DockUnavailable('未能对准斜退路线。')
                    self.wait_for(settled, 3., '斜退前底盘未停稳。', simulated=True)
                self.translate_dock_leg(base_pose, waypoint, heading, obstacles, backward=backward)
                self.wait_for(settled, 3., '移出狭窄起点后底盘未停稳。', simulated=True)
                return
            except (DockUnavailable, LidarMotionBlocked) as exc:
                if attempt == 3:
                    raise DockUnavailable(f'无法安全移出当前起点。{exc}') from exc
                if isinstance(exc, LidarMotionBlocked):
                    hit = self.lidar_hit_box(exc)
                    if hit is not None:
                        extra_obstacles.append(hit)
                rejected.append((heading, backward))
                self.get_logger().warning(f'{exc} 从停车后的实测位置检查其他移动路线。')
            finally:
                self.send_base_speed()

    def lidar_hit_box(self, blocked):
        vision = self.perception
        if vision is None or blocked.point is None:
            return None
        pose = vision.odom_at(vision.scan_stamp)
        if pose is None:
            return None
        hit = compose(compose(vision.correction, pose),
                      (np.array([*blocked.point, .30]), Rotation.identity()))
        return '雷达实测障碍', [.04, .04, .10], hit

    def drive_to_workcell(self, frame, *, behind_rack=False, guard=None, extra_obstacles=()):
        motion_scale = 0.6 if guard is not None else 1.0
        obstacles = frame.obstacles([*self.navigation_boxes(), *extra_obstacles])

        self.wait_for_base_feedback(require_arm=guard is not None)

        def base_pose():
            if guard is not None:
                guard()
            position, yaw = self.measured_base()
            return frame.local(position), heading_error(yaw, frame.yaw)

        start, yaw = base_pose()
        p, world_yaw = self.measured_base()
        self.get_logger().info(f'底盘实测起点 ({p[0]:.2f}, {p[1]:.2f}) m，朝向 {math.degrees(world_yaw):+.1f}°。')
        if dock_pose_acceptable(start, yaw):
            self.get_logger().info('Husky 已在工位，正在确认停稳。')
        else:
            for attempt in range(2):
                try:
                    route = DockRoute([]) if can_join_dock(start, yaw, obstacles) else plan_route(start, obstacles, yaw)
                except RuntimeError as exc:
                    raise DockAdvanceBlocked(str(exc)) from exc
                self.wait_for_base_feedback(require_arm=guard is not None)
                current, current_yaw = base_pose()
                needs_stage = (not route.waypoints and route.connector is None
                               and not can_join_dock(current, current_yaw, obstacles))
                if (not needs_stage and np.linalg.norm(current - start) <= 0.04
                        and abs(heading_error(current_yaw, yaw)) <= 0.10):
                    break
                if attempt == 1:
                    raise DockAdvanceBlocked('规划期间底盘仍在移动，已停车。')
                self.get_logger().info('规划期间底盘位姿有变化，从最新实测位置重新规划。')
                start, yaw = current, current_yaw
            points = route.waypoints if route.connector is None else [*route.waypoints, route.connector]
            if points:
                world_route = [frame.world(point) for point in points]
                self.get_logger().info('A* 底盘路点 ' + ' → '.join(f'({x:.2f}, {y:.2f})' for x, y in world_route))
            else:
                self.get_logger().info('Husky 已在进站区，重新对准停靠中心线。')
            for i, waypoint in enumerate(route.waypoints):
                tolerance = 0.010 if i == len(route.waypoints) - 1 else 0.025
                self.follow_grid_waypoint(base_pose, waypoint, obstacles, tolerance, motion_scale)

            if route.connector is not None:
                position, yaw = base_pose()
                heading = connector_heading(position, route.connector, yaw, obstacles)
                if heading is None:
                    raise DockAdvanceBlocked('实测位姿无法接入狭窄进站路线。')
                self.get_logger().info('已通过车身轮廓检查，先对准斜向进站线，再低速直行。')
                if not self.turn_camera_toward(frame.yaw + heading, guard, tolerance=.012):
                    raise DockAdvanceBlocked('狭窄进站路线未对准。')
                try:
                    self.translate_dock_leg(base_pose, route.connector, heading, obstacles, backward=False)
                except DockUnavailable as exc:
                    raise DockAdvanceBlocked(str(exc)) from exc

            aligned_since = None

            def align():
                nonlocal aligned_since
                position, yaw = base_pose()
                desired = dock_heading(position)
                if not dock_rotation_clear(position, yaw, desired, obstacles):
                    raise DockAdvanceBlocked('对准工位时转向空间不足，已停车。')
                error = heading_error(desired, yaw)
                self.send_base_speed(angular=np.clip(1.6 * error, -0.45, 0.45) if abs(error) > 0.016 else 0.0)
                still = abs(error) <= 0.016 and self.base_motion[0] < 0.006 and self.base_motion[1] < 0.025
                now = self.get_clock().now().nanoseconds / 1e9
                aligned_since = (now if aligned_since is None else aligned_since) if still else None
                return aligned_since is not None and now - aligned_since >= 0.35

            # Close to the bench, the docking controller checks the smaller swept footprint.
            if points or (abs(yaw) > 0.50 and clear_segment(start, start, obstacles)):
                self.wait_for_base_motion(align, 18.0, '底盘没能对准工位。', timeout_error=DockAdvanceBlocked)

            dock_started = self.get_clock().now().nanoseconds / 1e9
            last_report = None
            last_progress = None

            def dock():
                nonlocal last_report, last_progress
                position, yaw = base_pose()
                now = self.get_clock().now().nanoseconds / 1e9
                try:
                    linear, angular = dock_command(position, yaw, obstacles)
                    linear, angular = self.send_base_speed(linear, angular,
                                                            creep=0. < DOCK_STOP_X - position[0] <= .06)
                except (LidarMotionBlocked, DockAdvanceBlocked) as exc:
                    self.send_base_speed()
                    if not isinstance(exc, DockPoseBlocked) and dock_pose_acceptable(position, yaw):
                        self.get_logger().info(f'{exc} 当前位姿已在工位允许误差内，开始确认停稳。')
                        return True
                    if isinstance(exc, DockAdvanceBlocked):
                        raise
                    raise DockEntryBlocked(f'{exc} 当前进站 x={position[0]:.3f} m，'
                                           f'距目标还有 {1000 * (DOCK_STOP_X - position[0]):.0f} mm。',
                                           exc.point) from exc
                if position[0] >= DOCK_STOP_X:
                    return True
                if (last_progress is None or np.linalg.norm(position - last_progress[1]) >= 0.002
                        or abs(heading_error(yaw, last_progress[2])) >= 0.012):
                    last_progress = now, position, yaw
                elif now - last_progress[0] >= 3.0:
                    self.send_base_speed()
                    if dock_pose_acceptable(position, yaw):
                        self.get_logger().info('低速精停已在工位允许误差内，开始确认停稳。')
                        return True
                    raise DockAdvanceBlocked(f'精停连续 3 秒仿真时间没有有效位移或转向，底盘已停车。'
                                       f'距目标还有 {1000 * (DOCK_STOP_X - position[0]):.0f} mm，'
                                       f'线速度指令 {linear:.3f} m/s，角速度指令 {angular:+.3f} rad/s。')
                if last_report is None or now - last_report[0] >= 2.0:
                    advance = ''
                    if last_report is not None:
                        dx = position[0] - last_report[1]
                        advance = f'，沿进站方向平均速度 {dx / (now - last_report[0]):+.3f} m/s'
                    self.get_logger().info(
                        f'末段停靠仿真时间 +{now - dock_started:.1f} 秒，x={position[0]:.3f} m，'
                        f'横向偏差 {1000 * position[1]:+.0f} mm，朝向 {math.degrees(yaw):+.1f}°，'
                        f'线速度指令 {linear:.3f} / 里程计 {self.base_motion[0]:.3f} m/s，'
                        f'角速度指令 {angular:+.3f} rad/s{advance}。')
                    last_report = now, position[0]
                return False

            self.wait_for_base_motion(dock, 25.0, '底盘末段停靠超过 25 秒仿真时间。',
                                      timeout_error=DockAdvanceBlocked)

        stopped_since = None

        def stationary():
            nonlocal stopped_since
            position, yaw = base_pose()
            self.send_base_speed()
            if not dock_pose_acceptable(position, yaw):
                raise DockAdvanceBlocked(f'Husky 停靠超出工位允许误差。实测位置 '
                                   f'({position[0]:.3f}, {position[1]:.3f}) m，朝向 {math.degrees(yaw):+.1f}°。')
            still = self.base_motion[0] < 0.006 and self.base_motion[1] < 0.025
            now = self.get_clock().now().nanoseconds / 1e9
            stopped_since = (now if stopped_since is None else stopped_since) if still else None
            return stopped_since is not None and now - stopped_since >= 0.4

        self.wait_for(stationary, 5.0, 'Husky 尚未停稳。', simulated=True)
        self.get_logger().info('Husky 已在货架旁停稳。' if behind_rack else 'Husky 已在抓取工位停稳。')

    def follow_grid_waypoint(self, base_pose, waypoint, obstacles, tolerance, motion_scale=1.):
        def follow():
            position, yaw = base_pose()
            if not clear_segment(position, waypoint, obstacles):
                raise DockAdvanceBlocked('底盘偏离安全通道，已停车。')
            command = track_waypoint(position, yaw, waypoint, tolerance)
            linear, angular = command or (0., 0.)
            self.send_base_speed(motion_scale * linear, motion_scale * angular)
            return command is None

        position, _ = base_pose()
        distance = math.dist(waypoint, position)
        timeout = max(45., 15. + distance / (.11 * motion_scale))
        self.wait_for_base_motion(follow, timeout, '底盘到路点超时。', timeout_error=DockAdvanceBlocked)

    def back_out_to_staging(self, frame, guard=None, *, blocked_boxes=()):
        """从狭窄工位倒车到可旋转/可重规划的进站点。"""
        self.base_start = None
        extra_obstacles = list(blocked_boxes)

        def base_pose():
            if guard is not None:
                guard()
            position, yaw = self.measured_base()
            return frame.local(position), heading_error(yaw, frame.yaw)

        def stationary():
            base_pose()
            return self.base_motion[0] < .006 and self.base_motion[1] < .025

        for attempt in range(3):
            self.wait_for_base_feedback(require_arm=guard is not None)
            self.wait_for(stationary, 3., '准备倒车时底盘未停稳。', simulated=True)
            self.update_workcell_geometry()
            obstacles = frame.obstacles([*self.navigation_boxes(), *extra_obstacles])
            start, yaw = base_pose()
            try:
                route = plan_dock_exit(start, yaw, obstacles)
                if guard is not None:
                    self.wait_for_base_feedback(require_arm=True)
                for waypoint, heading in route:
                    self.reverse_exit_leg(base_pose, waypoint, heading, obstacles)
                self.wait_for(stationary, 3., '倒出后底盘未停稳。', simulated=True)
                return
            except (DockUnavailable, LidarMotionBlocked) as exc:
                self.send_base_speed()
                if isinstance(exc, LidarMotionBlocked):
                    hit = self.lidar_hit_box(exc)
                    if hit is not None:
                        extra_obstacles.append(hit)
                if attempt == 2:
                    raise
                self.get_logger().warning(f'{exc} 停车刷新传感器，从当前位姿重新规划出口。')
                if self.perception is not None:
                    refreshed_at = self.get_clock().now().nanoseconds / 1e9
                    self.wait_for(lambda: self.perception.scan_grid_stamp >= refreshed_at + .35,
                                  2.0, '倒车重规划时没有新的雷达和里程计反馈。', simulated=True)
            finally:
                self.send_base_speed()

    def reverse_exit_leg(self, base_pose, waypoint, heading, obstacles):
        position, yaw = base_pose()
        if abs(heading_error(heading, yaw)) > .016:
            self.get_logger().info(f'直退通道受限，转向 {math.degrees(heading):+.1f}° 后斜退。')
            def align():
                position, yaw = base_pose()
                if not dock_rotation_clear(position, yaw, heading, obstacles):
                    raise DockUnavailable('倒车换向空间被挡住。')
                error = heading_error(heading, yaw)
                self.send_base_speed(angular=float(np.clip(1.8 * error, -.30, .30)) if abs(error) > .016 else 0.)
                return abs(error) <= .016 and self.base_motion[1] < .025

            self.wait_for_base_motion(align, 8., '倒车换向未完成。', timeout_error=DockUnavailable)

        self.get_logger().info(f'工位倒车目标，纵向 {waypoint[0]:+.3f} m，横向 {waypoint[1]:+.3f} m。')
        self.translate_dock_leg(base_pose, waypoint, heading, obstacles, backward=True)

    def translate_dock_leg(self, base_pose, waypoint, heading, obstacles, *, backward):
        sign = -1 if backward else 1
        direction = sign * np.array([math.cos(heading), math.sin(heading)])
        lateral = np.array([-direction[1], direction[0]])
        closest = math.inf
        last_progress = None

        def translate():
            nonlocal closest, last_progress
            position, yaw = base_pose()
            delta = waypoint - position
            remaining = np.dot(delta, direction)
            if abs(np.dot(delta, lateral)) > .025 or abs(heading_error(heading, yaw)) > .045:
                raise DockUnavailable('底盘偏离已规划的直线路线。')
            if remaining <= .005:
                self.send_base_speed()
                return True
            now = self.get_clock().now().nanoseconds / 1e9
            if remaining < closest - .002:
                closest, last_progress = remaining, now
            elif now - last_progress >= 3.:
                raise DockUnavailable('连续 3 秒仿真时间没有沿计划方向移动。')
            speed = min(.065, max(.025, .65 * remaining))
            # 只检查本段将执行的距离，避免临近终点时把路点后方的障碍误算到本段。
            end = position + sign * np.array([math.cos(yaw), math.sin(yaw)]) * min(.04, remaining)
            if not reverse_segment_clear(position, end, yaw if backward else yaw + math.pi, obstacles):
                raise DockUnavailable('沿当前朝向移动的通道被障碍挡住。')
            self.send_base_speed(sign * speed, creep=True)
            return False

        self.wait_for_base_motion(translate, 32., '沿当前朝向移动超时。', timeout_error=DockUnavailable)

    def missing_feedback(self):
        missing = []
        now = time.monotonic()
        for label, topic, required, observed, stamp in (
            ('底盘与末端位姿', POSE_TOPIC if self.perception is None else NAMESPACE + '/platform/odom',
             self.required_frames, self.pose_frames, self.scene_time),
            ('关节状态', JOINT_STATE_TOPIC, REQUIRED_JOINTS, self.joint_names, self.joint_time),
        ):
            if observed is None:
                missing.append(f'{label}话题 {topic} 没有数据')
            elif now - stamp >= 0.8:
                absent = [name for name in required if name not in observed]
                detail = f"缺少 {'、'.join(absent)}" if absent else '数据已停止更新'
                missing.append(f'{label}{detail}')
        return missing

    def require_parked_base(self):
        if not self.fresh_sim_feedback(self.base_pose_sim_time, self.scene_time):
            raise RuntimeError('Gazebo 位姿反馈中断。')
        displacement, rotation = relative(self.base_start, self.poses[BASE])
        if np.linalg.norm(displacement[:2]) > 0.012 or rotation.magnitude() > 0.035:
            raise RuntimeError('底盘在抓取过程中移动，已停止机械臂动作。')

    def fresh_sim_feedback(self, stamp, received):
        now = self.get_clock().now().nanoseconds / 1e9
        return stamp is not None and 0.0 <= now - stamp < 0.25 and time.monotonic() - received < 10.0

    def wait_for(self, condition, timeout, message, *, simulated=False, timeout_error=RuntimeError):
        now = (lambda: self.get_clock().now().nanoseconds / 1e9) if simulated else time.monotonic
        started = last_time = now()
        last_clock_progress = time.monotonic()
        while rclpy.ok():
            current = now()
            if simulated:
                if current < last_time or time.monotonic() - last_clock_progress >= 10.0:
                    self.send_base_speed()
                    raise RuntimeError('Gazebo 仿真时钟回退或停止，已停止底盘。')
                if current > last_time:
                    last_time, last_clock_progress = current, time.monotonic()
            if current - started >= timeout:
                break
            if self.base_start is not None:
                self.require_parked_base()
            if condition():
                return
            executor = getattr(self, 'control_executor', None)
            if executor is None:
                rclpy.spin_once(self, timeout_sec=0.05)
            else:
                executor.spin_once(timeout_sec=0.05)
        raise timeout_error(message)

    def wait_future(self, future, timeout, message):
        self.wait_for(future.done, timeout, message)
        return future.result()

    def begin_goal(self, client, goal, description):
        handle = self.wait_future(client.send_goal_async(goal), 6.0, f'{description}未收到动作确认。')
        if not handle.accepted:
            raise RuntimeError(f'{description}被控制器拒绝。')
        return handle

    def send_goal(self, client, goal, description, timeout=35.0, *, simulated=False, guard=None):
        if guard is not None:
            guard()
        handle = self.begin_goal(client, goal, description)
        self.active_goal = handle
        future = handle.get_result_async()

        def finished():
            if guard is not None:
                guard()
            return future.done()

        self.wait_for(finished, timeout, f'{description}超时。', simulated=simulated)
        response = future.result()
        self.active_goal = None
        return response

    def apply_scene(self, *, objects=(), attached=(), allowed_collisions=None):
        scene = PlanningScene(is_diff=True)
        if allowed_collisions is not None:
            scene.allowed_collision_matrix = allowed_collisions
        scene.world.collision_objects = list(objects)
        scene.robot_state = RobotState(is_diff=True, attached_collision_objects=list(attached))
        result = self.wait_future(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)),
                                  6.0, 'MoveIt 未更新工作台障碍物。')
        if not result.success:
            raise RuntimeError('MoveIt 拒绝了场景更新。')

    def record_workcell(self):
        self.update_workcell_geometry()
        base = self.poses[BASE]
        obstacles = [collision_box(name, size, relative(base, pose)) for name, size, pose in self.boxes]
        obstacles.extend(collision_box(name, size, relative(base, self.poses[name]))
                         for name, (_, size) in self.items.items()
                         if not (self.carton_attached and name == self.item))
        self.apply_scene(objects=obstacles)

    def solve_pose(self, target, seed_angles=None):
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name, ik.ik_link_name = GROUP, FLANGE
        ik.pose_stamped = PoseStamped(pose=pose_message(relative(self.poses[BASE], target)))
        ik.pose_stamped.header.frame_id = BASE
        seed = dict(zip(self.joint_state.name, self.joint_state.position))
        if seed_angles is not None:
            seed.update(zip(ARM_JOINTS, seed_angles))
        ik.robot_state = RobotState(is_diff=True, joint_state=JointState(name=list(seed),
                                                                       position=list(seed.values())))
        ik.timeout.sec = 1
        ik.avoid_collisions = True
        result = self.wait_future(self.ik_client.call_async(req), 5.0, 'MoveIt 逆运动学没有返回。')
        if result.error_code.val == MoveItErrorCodes.NO_IK_SOLUTION:
            raise NoCollisionFreeIK(f'目标位姿没有无碰撞逆解（MoveIt {result.error_code.val}）。')
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'目标位姿没有无碰撞逆解（MoveIt {result.error_code.val}）。')
        joints = result.solution.joint_state
        solution = dict(zip(joints.name, joints.position))
        return [solution[joint] for joint in ARM_JOINTS]

    def move_to_tool_pose(self, target, description, *, seed_angles=None, guard=None, verify_execution=False):
        angles = self.solve_pose(target, seed_angles)
        return self.move_to_arm_joints(angles, description, guard=guard, verify_execution=verify_execution)

    def move_to_arm_joints(self, angles, description, *, guard=None, verify_execution=False):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = GROUP
        request.start_state.is_diff = True
        request.num_planning_attempts = 5
        request.allowed_planning_time = 8.0
        request.max_velocity_scaling_factor = 0.25 if guard is not None else 0.5
        request.max_acceleration_scaling_factor = 0.25 if guard is not None else 0.4
        request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=position, tolerance_above=0.012,
                            tolerance_below=0.012, weight=1.0)
            for name, position in zip(ARM_JOINTS, angles)
        ])]
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        goal.planning_options.plan_only = verify_execution
        for attempt in range(3):
            if verify_execution:
                self.wait_for(lambda: self.fresh_sim_feedback(self.joint_sim_time, self.joint_time),
                              3.0, '预抓取规划前未收到新关节状态。', simulated=True)
                request.start_state.joint_state = self.joint_state
            result = self.send_goal(self.move_group, goal, description, timeout=60.0,
                                    simulated=guard is not None, guard=guard)
            code = result.result.error_code.val
            if result.status == GoalStatus.STATUS_SUCCEEDED and code == MoveItErrorCodes.SUCCESS:
                planned = result.result.planned_trajectory.joint_trajectory
                if verify_execution:
                    execution = self.execute_verified_arm_plan(planned, description)
                    if (execution.status == GoalStatus.STATUS_SUCCEEDED
                            and execution.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL):
                        return dict(zip(planned.joint_names, planned.points[-1].positions))
                    if (execution.status == GoalStatus.STATUS_ABORTED
                            and execution.result.error_code == FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED
                            and request.max_velocity_scaling_factor > .25):
                        self.require_valid_carry_state('预抓取重规划起点')
                        self.get_logger().warning('预抓取关节未到位，从实测关节位置重新规划一次低速轨迹。')
                        request.max_velocity_scaling_factor = .25
                        request.max_acceleration_scaling_factor = .20
                        if attempt < 2:
                            continue
                    raise RuntimeError(f'{description}的关节控制器未到位（{execution.result.error_code} '
                                       f'{execution.result.error_string}）。')
                if planned.points:
                    return dict(zip(planned.joint_names, planned.points[-1].positions))
                return dict(zip(ARM_JOINTS, angles))
            if code != MoveItErrorCodes.INVALID_MOTION_PLAN or attempt == 2:
                error = (ArmPlanUnavailable if code in (MoveItErrorCodes.PLANNING_FAILED,
                                                        MoveItErrorCodes.INVALID_MOTION_PLAN) else RuntimeError)
                raise error(f'{description}规划或执行失败（MoveIt {code}）。')
            self.get_logger().info(f'{description}路径未通过 MoveIt 校验，重新规划（第 {attempt + 2}/3 次）。')

    def execute_verified_arm_plan(self, trajectory, description):
        if (not trajectory.points or len(trajectory.joint_names) != len(ARM_JOINTS)
                or set(trajectory.joint_names) != set(ARM_JOINTS)
                or any(len(point.positions) != len(ARM_JOINTS) for point in trajectory.points)):
            raise RuntimeError(f'{description}返回了不完整的关节轨迹。')
        self.wait_for(lambda: self.fresh_sim_feedback(self.joint_sim_time, self.joint_time),
                      3.0, '执行前未收到新关节状态。', simulated=True)
        actual = dict(zip(self.joint_state.name, self.joint_state.position))
        first = trajectory.points[0]
        start_error = max(abs(heading_error(position, actual[name]))
                          for name, position in zip(trajectory.joint_names, first.positions))
        if start_error > .01:
            raise RuntimeError(f'{description}轨迹起点偏差 {start_error:.3f} rad，已停止执行。')
        duration = stamp_seconds(trajectory.points[-1].time_from_start)
        if not 0. < duration <= 60.:
            raise RuntimeError(f'{description}轨迹时长异常（{duration:.2f} 秒）。')
        goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        goal.trajectory.header.stamp.sec = goal.trajectory.header.stamp.nanosec = 0
        goal.goal_time_tolerance.sec = 3
        goal.goal_tolerance = [JointTolerance(name=name, position=.025, velocity=.08)
                               for name in trajectory.joint_names]
        return self.send_goal(self.arm, goal, description, timeout=duration + 5., simulated=True)

    def plan_straight(self, target, description, *, via=()):
        request = GetCartesianPath.Request()
        request.header.frame_id = BASE
        request.start_state.is_diff = True
        request.group_name, request.link_name = GROUP, FLANGE
        request.waypoints = [pose_message(relative(self.poses[BASE], point)) for point in (*via, target)]
        request.max_step = 0.004
        request.revolute_jump_threshold = 0.35
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = 0.25
        request.max_acceleration_scaling_factor = 0.25
        result = self.wait_future(self.cartesian_client.call_async(request), 7.0, f'{description}规划超时。')
        if (result.error_code.val != MoveItErrorCodes.SUCCESS or result.fraction < 0.999
                or not result.solution.joint_trajectory.points):
            raise IncompleteCartesianPath(f'{description}只规划到 {result.fraction:.0%}，未执行。')
        return result.solution

    def require_valid_carry_state(self, description='当前载物姿态'):
        request = GetStateValidity.Request(robot_state=RobotState(is_diff=True), group_name=GROUP)
        result = self.wait_future(self.state_validity.call_async(request), 5.0, 'MoveIt 未返回载物姿态检查。')
        if not result.valid:
            collisions = sorted({f'{c.contact_body_1} ↔ {c.contact_body_2}' for c in result.contacts})
            detail = '、'.join(collisions[:4]) or 'MoveIt 没有返回碰撞体名称'
            raise RuntimeError(f'{description}未通过碰撞校验，已停止机械臂。{detail}。')

    def move_straight(self, target, description, *, simulated=False, guard=None, via=(), max_duration=60.):
        goal = ExecuteTrajectory.Goal(trajectory=self.plan_straight(target, description, via=via))
        timeout = 35.0
        if simulated:
            points = goal.trajectory.joint_trajectory.points
            duration = stamp_seconds(points[-1].time_from_start)
            if not 0.0 <= duration <= max_duration:
                raise ArmPlanUnavailable(f'{description}的直线轨迹预计 {duration:.1f} 秒，未执行。')
            timeout = max(timeout, 1.25 * duration + 5.0)
            if duration >= 12.0:
                self.get_logger().info(f'{description}预计需要 {duration:.1f} 秒仿真时间，'
                                       f'执行超时设为 {timeout:.1f} 秒。')
        action = self.send_goal(self.execute, goal, description, timeout=timeout, simulated=simulated, guard=guard)
        if (action.status != GoalStatus.STATUS_SUCCEEDED
                or action.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError(f'{description}执行失败（MoveIt {action.result.error_code.val}）。')

    def move_free_with_carton(self, target, description, holding):
        holding()
        joint_targets = None
        try:
            self.move_straight(target, description, simulated=True, guard=holding)
        except ArmPlanUnavailable as exc:
            self.get_logger().info(f'{exc} 尝试 MoveIt 关节空间避障规划。')
            self.require_valid_carry_state()
            joint_targets = self.move_to_tool_pose(target, description, guard=holding)
        self.confirm_tool(target, description, joint_targets=joint_targets, simulated=True)
        holding()

    def lift_carton(self, since, rest_height):
        # Break contact with the narrow support before committing to the full lift.
        tip, rotation = self.poses[FLANGE]
        initial_grip = relative(self.poses[FLANGE], self.poses[self.item])
        self.lift_segment((tip + [0, 0, 0.020], rotation), since, rest_height, 0.010, initial_grip)
        self.lift_segment((tip + [0, 0, LIFT], rotation), since, rest_height, 0.070, initial_grip)
        if self.perception is not None:
            # 离开窄支座后，物块可能在仍接触双指的情况下轻微重新贴合。
            # 观察相对位姿是否已经稳定，再以离台后位姿建立运输参考。
            stable = None

            def settled_grasp():
                nonlocal stable
                now = self.get_clock().now().nanoseconds / 1e9
                feedback = self.grasp_feedback
                if (feedback is None or not 0. <= now - feedback[0] <= .18
                        or not self.touching_both(since)):
                    stable = None
                    return False
                stamp, grip = feedback
                shift, turn = relative(self.grasp_reference, grip)
                if np.linalg.norm(shift) > .008 or turn.magnitude() > .35:
                    raise RuntimeError('离台后物块仍在滑移，已停止运输。')
                if stable is None:
                    stable = stamp, grip
                    return False
                shift, turn = relative(stable[1], grip)
                if np.linalg.norm(shift) > .0015 or turn.magnitude() > .035:
                    stable = stamp, grip
                    return False
                if stamp - stable[0] < .25:
                    return False
                self.grasp_reference = self.sensor_grip = grip
                self.poses[self.item] = compose(self.poses[FLANGE], grip)
                return True

            self.wait_for(settled_grasp, 2., '离台后未确认物块仍稳定夹持。', simulated=True)

    def lift_segment(self, target, since, rest_height, required_height, initial_grip):
        description = '抬升纸箱'
        tip, _ = self.poses[FLANGE]
        trajectory = self.plan_straight(target, description).joint_trajectory
        final = trajectory.points[-1]
        duration = final.time_from_start.sec + final.time_from_start.nanosec / 1e9
        if not 0.0 < duration <= 15.0:
            raise RuntimeError(f'抬升规划时长异常（{duration:.1f} 秒），未执行。')
        goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        goal.trajectory.header.stamp.sec = goal.trajectory.header.stamp.nanosec = 0
        goal.goal_time_tolerance.sec = 3
        goal.goal_tolerance = [JointTolerance(name=name, position=0.025, velocity=0.08)
                               for name in trajectory.joint_names]
        self.active_goal = self.begin_goal(self.arm, goal, description)
        action = self.active_goal.get_result_async()
        sim_started = self.get_clock().now().nanoseconds / 1e9
        wall_started = time.monotonic()
        next_report = wall_started + 12.0
        initial_joints = dict(zip(self.joint_state.name, self.joint_state.position))
        self.get_logger().info(f'机械臂已接收抬升轨迹，预计仿真时间 {duration:.1f} 秒。')
        stable_since = None
        lost_since = None
        peak_height = self.poses[self.item][0][2]

        def grip_motion():
            now = self.get_clock().now().nanoseconds / 1e9
            if self.grasp_feedback is not None and 0. <= now - self.grasp_feedback[0] <= .18:
                shift, twist = relative(self.grasp_reference, self.grasp_feedback[1])
            else:
                grip = relative(self.poses[FLANGE], self.poses[self.item])
                shift, twist = relative(initial_grip, grip)
            return np.linalg.norm(shift), math.degrees(twist.magnitude())

        def lifted():
            nonlocal stable_since, lost_since, peak_height, next_report
            sim_now = self.get_clock().now().nanoseconds / 1e9
            wall_now = time.monotonic()
            tip_error, angle = relative(target, self.poses[FLANGE])
            height = self.poses[self.item][0][2]
            peak_height = max(peak_height, height)
            contacting = self.touching_both(since)
            lost_since = None if contacting else (lost_since or sim_now)
            shift, tilt = grip_motion()
            if (shift > 0.008 or peak_height - height > 0.008
                    or (lost_since is not None and sim_now - lost_since > 0.10)):
                raise RuntimeError('检测到纸箱滑脱，已终止抬升。')
            finished = action.done()
            if finished and action.result().status != GoalStatus.STATUS_SUCCEEDED:
                response = action.result().result
                raise RuntimeError(f'抬升控制器中止（{response.error_code} {response.error_string}）。')
            # Wait for the first motion to finish before replacing its controller goal.
            held = (finished and contacting and height - rest_height >= required_height
                    and np.linalg.norm(tip_error) <= 0.009 and angle.magnitude() <= 0.07)
            stable_since = (sim_now if stable_since is None else stable_since) if held else None
            if stable_since is not None and sim_now - stable_since >= 0.12:
                return True
            if wall_now >= next_report:
                elapsed = sim_now - sim_started
                rate = elapsed / (wall_now - wall_started)
                self.get_logger().info(f'抬升中，仿真进度 {sim_now - sim_started:.2f}/{duration:.2f} 秒，'
                                       f'本段平均实时速率 {rate:.1%}，'
                                       f'纸箱已升高 {100 * (height - rest_height):.1f} cm，'
                                       f'纸箱相对夹爪偏移 {1000 * shift:.1f} mm，转动 {tilt:.1f}°。')
                next_report = wall_now + 12.0
            return False

        try:
            self.wait_for(lifted, duration + 3.0, '抬升超过仿真时间，未达到实测目标。', simulated=True)
        except RuntimeError as exc:
            hand_height = self.poses[FLANGE][0][2] - tip[2]
            carton_height = self.poses[self.item][0][2] - rest_height
            elapsed = self.get_clock().now().nanoseconds / 1e9 - sim_started
            actual_joints = dict(zip(self.joint_state.name, self.joint_state.position))
            max_motion = max(abs(actual_joints[name] - initial_joints[name]) for name in trajectory.joint_names)
            shift, tilt = grip_motion()
            raise RuntimeError(f'{exc} 本段夹爪上升 {100 * hand_height:.1f} cm，'
                               f'纸箱累计上升 {100 * carton_height:.1f} cm，'
                               f'纸箱相对夹爪偏移 {1000 * shift:.1f} mm，转动 {tilt:.1f}°，'
                               f'夹爪关节实测 {actual_joints[GRIPPER_JOINT]:.3f} rad，'
                               f'双侧接触 {"有" if self.touching_both(since) else "无"}，'
                               f'仿真走了 {elapsed:.2f} 秒，关节最大变化 {max_motion:.3f} rad。') from exc
        # Once the physical lift is stable, leave the arm holding its final command.
        self.active_goal = None

    def carrying_guard(self, since, held):
        """返回运输守护回调：持续检查双指接触、物体高度和相对夹爪位姿。"""
        lost_since = None

        def holding():
            nonlocal lost_since
            now = self.get_clock().now().nanoseconds / 1e9
            source = '视觉/关节估计' if self.perception is not None else 'Gazebo 实测'
            if self.grasp_feedback is not None and 0. <= now - self.grasp_feedback[0] <= .18:
                source = 'Gazebo 实测'
                shift, turn = relative(self.grasp_reference, self.grasp_feedback[1])
            else:
                shift, turn = relative(held, relative(self.poses[FLANGE], self.poses[self.item]))
            contact = self.touching_both(since)
            if contact:
                lost_since = None
            elif lost_since is None:
                lost_since = now
            distance, angle = np.linalg.norm(shift), turn.magnitude()
            if (distance > 0.008 or angle > 0.15
                    or (lost_since is not None and now - lost_since > 0.10)):
                name = ITEM_LABELS[self.item]
                raise RuntimeError(f'转运中{name}触发夹持保护。{source}相对夹爪偏移 {1000 * distance:.1f} mm、'
                                   f'转动 {math.degrees(angle):.1f}°，双侧接触 {"有" if contact else "无"}。')

        return holding

    def place_with_dock_recovery(self, since, dock, *, on_rack=False):
        """放置规划失败时保持夹持，调整底盘停靠位后重新规划。"""
        pickup_dock = dock
        rejected = []
        stowed_on_base = None
        destination = '货架' if on_rack else '孔位'
        for attempt in range(3):
            try:
                self.place_carton(since, on_rack=on_rack)
                break
            except ArmPlanUnavailable as exc:
                if attempt == 2 or not (self.picked and self.carton_attached):
                    raise
                rejected.append(dock.world((DOCK_STOP_X, 0.)))
                self.get_logger().warning(f'{exc} 保持夹持，收臂后重新选择{destination}放置停靠点。')
                if not on_rack:
                    _, floor = self.work_surface(POCKET_FLOOR)
                    local, _ = relative(floor, self.poses[self.item])
                    if local[2] < .10 and np.linalg.norm(local[:2]) < .14:
                        # 从下放姿态恢复时，先竖直退出孔沿，再向车体方向收回。
                        held = relative(self.poses[FLANGE], self.poses[self.item])
                        holding = self.carrying_guard(since, held)
                        tip, tool = self.poses[FLANGE]
                        raised = tip + floor[1].apply([0., 0., .085]), tool
                        self.move_straight(raised, '换位前抬离孔沿', simulated=True, guard=holding)
                        self.confirm_tool(raised, '换位前抬离孔沿', tolerance=.008, simulated=True)
                stowed_on_base, holding = self.stow_carton_for_transport(since)
                self.back_out_to_staging(dock, holding)
                dock = self.approach_workcell(behind_rack=on_rack, for_pocket=not on_rack, guard=holding,
                                              nearby=True, rejected_stops=rejected)
                self.base_start = self.poses[BASE]
                self.record_workcell()
                holding()
                self.get_logger().info(f'已在新的{destination}停靠点停稳，用实测底盘位姿重新规划放置。')

        if stowed_on_base is not None and not on_rack:
            retract = compose(self.poses[BASE], stowed_on_base)
            joints = self.move_to_tool_pose(retract, '收回空夹爪')
            self.confirm_tool(retract, '空夹爪收回', joint_targets=joints, simulated=True)
            self.require_valid_carry_state('返回取料位前的收臂姿态')

            def arm_stowed():
                self.require_stowed_arm(stowed_on_base)

            self.get_logger().info('绿色纸箱已放好，收回夹爪后返回取料工位抓取黄色方块。')
            self.back_out_to_staging(dock, arm_stowed)
            # 进站点可以只容许直线进退。按放置工位坐标系和实测雷达，
            # 先补完选停靠位时已检查过的出口，再让下一段导航转向。
            self.update_workcell_geometry()
            exit_obstacles = dock.obstacles(self.navigation_boxes())
            exit_position = dock.local(self.measured_base()[0])
            clearance = (TURN_CLEARANCE + ROUTE_PADDING,) * 2
            if not clear_segment(exit_position, exit_position, exit_obstacles, clearance):
                try:
                    self.drive_to_turn_space(dock, arm_stowed, ())
                except DockUnavailable as exc:
                    self.get_logger().warning(f'{exc} 从实测停车位置重新选择取料路线。')
            try:
                self.drive_to_workcell(pickup_dock, guard=arm_stowed)
                dock = pickup_dock
            except (DockAdvanceBlocked, LidarMotionBlocked) as exc:
                self.send_base_speed()
                self.get_logger().info(f'{exc} 原取料点暂时无法到达，重新选择取料位。')
                dock = self.approach_workcell(guard=arm_stowed, nearby=True, pick_item=YELLOW)
            self.base_start = self.poses[BASE]
        return dock

    def place_carton(self, since, *, on_rack=False):
        """将当前物体放入孔位或货架，退爪后再根据真实落位验收。"""
        surface_id = RACK_SHELF if on_rack else POCKET_FLOOR
        surface_name = '货架中层' if on_rack else '放置桌孔位'
        floor_size, floor_pose = self.work_surface(surface_id)
        surface = compose(floor_pose, (np.array([0., 0., floor_size[2] / 2]), Rotation.identity()))
        if not on_rack:
            offset, turn = relative(surface, self.poses[PLACEMENT_TABLE])
            if np.linalg.norm(offset) > 0.002 or turn.magnitude() > 0.02:
                raise RuntimeError('放置桌位姿和 MoveIt 场景不一致，保持夹持。')
        half_surface = np.asarray(floor_size[:2]) / 2
        held = relative(self.poses[FLANGE], self.poses[self.item])
        holding = self.carrying_guard(since, held)
        tool_from_carton = relative(held, (np.zeros(3), Rotation.identity()))
        dimensions = self.items[self.item][1]
        facing = Rotation.from_euler('z', math.pi) if on_rack else Rotation.identity()
        reach_in = 0.035 if on_rack else 0.0
        release = compose(surface, (np.array([reach_in, 0., dimensions[2] / 2 + 0.007]), facing))
        above_center = release[0].copy()
        clearance = 0.025 if on_rack else 0.12
        above_center[2] = max(self.poses[self.item][0][2], release[0][2] + clearance)
        above = compose((above_center, release[1]), tool_from_carton)
        lowered = compose(release, tool_from_carton)
        label = ITEM_LABELS[self.item]
        if on_rack:
            # Extend to just outside the shelf before raising the arm.
            pos, _ = self.poses[self.item]
            ready_center = surface[0] + surface[1].apply([half_surface[0] + 0.06, 0., 0.])
            ready_center[2] = pos[2]
            ready = compose((ready_center, release[1]), tool_from_carton)
            self.move_free_with_carton(ready, '把黄块移到搁板外侧', holding)
            raised_center = ready_center.copy()
            raised_center[2] = above_center[2]
            raised = compose((raised_center, release[1]), tool_from_carton)
            self.move_straight(raised, '货架外抬升黄块', simulated=True, guard=holding)
            self.confirm_tool(raised, '货架外抬升到位', simulated=True)
        self.get_logger().info(f'开始把{label}移到{surface_name}上方。')
        description = f'移到{surface_name}上方'
        if on_rack:
            outward = surface[1].apply([1., 0., 0.])
            for index, offset in enumerate((0., .020, .035)):
                approach = above[0] + offset * outward, above[1]
                release_tool = lowered[0] + offset * outward, lowered[1]
                try:
                    self.move_straight(release_tool, '进架并垂直下放黄块', simulated=True, guard=holding,
                                       via=(approach,), max_duration=18.)
                    lowered = release_tool
                    break
                except ArmPlanUnavailable as exc:
                    if index == 2:
                        raise
                    self.get_logger().info(f'{exc} 检查层板上更靠外的释放位置。')
        else:
            try:
                self.move_free_with_carton(above, description, holding)
            except NoCollisionFreeIK:
                # Keep the carton above the rim while reducing the required arm extension.
                above_center[2] = release[0][2] + 0.075
                above = compose((above_center, release[1]), tool_from_carton)
                self.get_logger().info('原预放置高度无无碰撞逆解，尝试在释放位置上方 7.5 cm 处对准。')
                self.move_free_with_carton(above, description, holding)
            self.move_straight(lowered, '垂直下放', simulated=True, guard=holding)
        # 这里只确认控制器已稳定到达下放位置附近，实际松爪由下方的物块
        # 包络、底面高度和夹持检查共同决定。
        self.confirm_tool(lowered, '下放到位', tolerance=0.004 if on_rack else 0.008, simulated=True)
        holding()

        fixture = 'rack' if on_rack else PLACEMENT_TABLE
        if self.perception is not None:
            local_floor = next(pose for name, _, pose in self.fixtures[fixture] if name == surface_id)
            local_surface = compose(local_floor, (np.array([0., 0., floor_size[2] / 2]), Rotation.identity()))
            self.placement_feedback = None
            self.placement_check = self.item, fixture, local_surface

        def measure_release_pose():
            if self.perception is None:
                return self.poses[self.item]
            # 腕部相机靠近孔沿时容易只看到物块的一部分。仿真松爪验收沿用
            # 落位检查的同帧物块/支撑面反馈，确保动作前后使用同一个参考。
            started = self.get_clock().now().nanoseconds / 1e9
            self.wait_for(lambda: self.placement_feedback is not None
                          and self.placement_feedback[0] >= started,
                          2., '缺少松爪前的物块与支撑面反馈，保持夹持。', simulated=True)
            return compose(surface, self.placement_feedback[1])

        placed = measure_release_pose()
        reach, bottom = carton_bounds_in_frame(surface, placed, dimensions)
        in_release_range = np.all(reach <= half_surface - .003) and .002 <= bottom <= .014
        if (on_rack and half_surface[0] - .003 < reach[0] <= half_surface[0] + .025
                and reach[1] <= half_surface[1] - .003 and .002 <= bottom <= .014):
            # 货架边缘的放置预案留得太靠外时，使用实测包络向层板中心补偿。
            center, _ = relative(surface, placed)
            shift = -math.copysign(reach[0] - half_surface[0] + .012, center[0])
            tip, tool = self.poses[FLANGE]
            inward = surface[1].apply([shift, 0., 0.])
            up = surface[1].apply([0., 0., .012])
            lowered = tip + inward, tool
            self.move_straight(lowered, '黄块向搁板中心微调', simulated=True, guard=holding,
                               via=((tip + up, tool), (tip + inward + up, tool)), max_duration=18.)
            self.confirm_tool(lowered, '黄块重新下放', tolerance=.006, simulated=True)
            holding()
            placed = measure_release_pose()
            reach, bottom = carton_bounds_in_frame(surface, placed, dimensions)
        elif not on_rack and not in_release_range:
            # 用松爪前的实测误差重新对准。先抬高避开孔沿，再修正横向与朝向。
            shift = release[0] - placed[0]
            turn = release[1] * placed[1].inv()
            if np.linalg.norm(shift) > .035 or turn.magnitude() > .18:
                raise ArmPlanUnavailable('绿箱离孔位释放姿态过远，保持夹持并重新选择停靠点。')
            normal = surface[1].apply([0., 0., 1.])
            tip, tool = self.poses[FLANGE]
            target = release[0] + turn.apply(tip - placed[0]), turn * tool
            raised = tip + .04 * normal, tool
            corrected_above = target[0] + .04 * normal, target[1]
            self.move_straight(target, '按实测绿箱位姿纠正下放', simulated=True, guard=holding,
                               via=(raised, corrected_above), max_duration=20.)
            self.confirm_tool(target, '绿箱重新下放', tolerance=.005, simulated=True)
            holding()
            placed = measure_release_pose()
            reach, bottom = carton_bounds_in_frame(surface, placed, dimensions)
        if np.any(reach > half_surface - 0.003) or not 0.002 <= bottom <= 0.014:
            raise ArmPlanUnavailable(
                f'{label}未进入{surface_name}的释放范围，底部离支撑面 {1000 * bottom:.1f} mm，'
                f'平面包络 {(1000 * reach).round(1).tolist()} mm，保持夹持。')
        placed_position, placed_rotation = placed
        surface_normal = surface[1].apply([0., 0., 1.])
        seated_estimate = placed_position - bottom * surface_normal, placed_rotation
        self.get_logger().info(f'{label}已对准{surface_name}，打开夹爪。')
        opened = time.monotonic()
        opening_sim = self.get_clock().now().nanoseconds / 1e9
        if self.perception is not None:
            self.placement_feedback = None
        self.sensor_grip = None
        self.grasp_reference = self.grasp_feedback = None
        self.command_gripper(0.0, simulated=True)
        self.picked = False
        stable_since = None
        placement_detail = ''

        def seated(*, final=False):
            nonlocal stable_since, placement_detail
            now = self.get_clock().now().nanoseconds / 1e9
            recent = (self.perception is None or (self.perception.visible(self.item, now)
                      and self.perception.seen[self.item][0] >= opening_sim))
            observed_pose = self.poses[self.item] if recent else seated_estimate
            reach, bottom = carton_bounds_in_frame(surface, observed_pose, dimensions)
            upright = relative(surface, observed_pose)[1].apply([0, 0, 1])[2] >= 0.98
            on_floor = self.floor_contact >= opening_sim and -0.003 <= now - self.floor_contact <= 0.08
            verified = not final or recent
            inside = np.all(reach <= half_surface) and abs(bottom) <= 0.004
            if self.placement_feedback is not None:
                stamp, relative_pose, _ = self.placement_feedback
                if stamp >= opening_sim and -.003 <= now - stamp <= .18:
                    # Use the sensed simulation pose for acceptance, including when the fingers occlude the tag.
                    reach, bottom = carton_bounds_in_frame((np.zeros(3), Rotation.identity()), relative_pose, dimensions)
                    upright = relative_pose[1].apply([0., 0., 1.])[2] >= .98
                    inside = np.all(reach <= half_surface + .003) and abs(bottom) <= .006
                    # Once contact is recorded its topic can go silent when the block settles.
                    on_floor = self.floor_contact >= opening_sim
                    verified = True
            fingers_clear = not self.touching_fingers(opened)
            placement_detail = (f'底面离支撑面 {1000 * bottom:+.1f} mm，'
                                f'平面包络 {(1000 * reach).round(1).tolist()} mm，'
                                f'支撑接触 {"有" if on_floor else "无"}，指尖已脱离 {"是" if fingers_clear else "否"}。')
            stable = verified and on_floor and upright and fingers_clear and inside
            stable_since = (now if stable_since is None else stable_since) if stable else None
            return stable_since is not None and now - stable_since >= 0.20

        try:
            self.wait_for(seated, 3.0, f'松爪后未确认{label}落到{surface_name}。', simulated=True)
        except RuntimeError as exc:
            raise RuntimeError(f'{exc} {placement_detail}') from exc
        if self.perception is not None and self.placement_feedback is not None:
            _, shelf_relative, base_relative = self.placement_feedback
            # 使用同帧底盘与物块位姿，避免把货架估计误差带入 MoveIt 的退爪碰撞模型。
            self.record_released_carton(pose=compose(surface, shelf_relative), base_pose=base_relative)
        elif self.perception is not None:
            now = self.get_clock().now().nanoseconds / 1e9
            recent = (self.perception.visible(self.item, now)
                      and self.perception.seen[self.item][0] >= opening_sim)
            observed_reach, observed_bottom = carton_bounds_in_frame(surface, self.poses[self.item], dimensions)
            in_place = np.all(observed_reach <= half_surface) and abs(observed_bottom) <= .008
            self.record_released_carton(pose=self.poses[self.item] if recent and in_place else seated_estimate)
        else:
            self.record_released_carton()
        self.get_logger().info(f'已确认{label}接触{surface_name}并脱离指尖，开始退爪。')
        self.retreat_after_release(surface, surface_name, on_rack=on_rack)
        stable_since = None
        try:
            self.wait_for(lambda: seated(final=True), 4.0,
                          f'退出后未确认{label}留在{surface_name}。', simulated=True)
        except RuntimeError as exc:
            raise RuntimeError(f'{exc} {placement_detail}') from exc
        finally:
            self.placement_check = None
        if self.perception is not None:
            recent = self.perception.visible(self.item, self.get_clock().now().nanoseconds / 1e9)
            reach, bottom = carton_bounds_in_frame(surface, self.poses[self.item], dimensions)
            self.record_released_carton(pose=self.poses[self.item] if recent and np.all(reach <= half_surface)
                                        and abs(bottom) <= .008 else seated_estimate)
        self.get_logger().info(f'放置完成，Gazebo 已确认{label}留在{surface_name}。')

    def retreat_after_release(self, surface, surface_name, *, on_rack):
        pos, rot = self.poses[FLANGE]
        description = f'夹爪退出{surface_name}'
        if not on_rack:
            retreat = pos + [0., 0., .08], rot
            self.move_straight(retreat, description, simulated=True)
        else:
            # Follow the shelf's outward axis instead of inheriting the tool's small pitch error.
            outward = surface[1].apply([1., 0., 0.])
            upward = surface[1].apply([0., 0., 1.])
            retreat = pos + .10 * outward, rot
            try:
                self.move_straight(retreat, description, simulated=True)
            except IncompleteCartesianPath as exc:
                try:
                    self.require_valid_carry_state('松爪后的机械臂姿态')
                except RuntimeError:
                    self.retreat_with_released_finger_clearance(retreat, description)
                    self.confirm_tool(retreat, '夹爪退出', simulated=True)
                    return
                self.get_logger().info(f'{exc} 尝试先向外抬离搁板，再退出。')
                retreat = retreat[0] + .02 * upward, rot
                via = (pos + .025 * outward + .02 * upward, rot)
                self.move_straight(retreat, description, simulated=True, via=(via,))
        self.confirm_tool(retreat, '夹爪退出', simulated=True)

    def retreat_with_released_finger_clearance(self, retreat, description):
        """已确认落位和脱指后，允许夹爪从放大碰撞模型的接触边缘退出。"""
        from copy import deepcopy

        self.wait_for(self.get_scene_client.service_is_ready, 3., '无法读取退爪碰撞场景。')
        request = GetPlanningScene.Request(components=PlanningSceneComponents(
            components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX))
        original = self.wait_future(self.get_scene_client.call_async(request), 4.,
                                    '读取退爪碰撞场景超时。').scene.allowed_collision_matrix
        allowed = deepcopy(original)
        # 只改刚松开的物块与两个远端夹指的接触关系，保留其他碰撞检查。
        for name in (self.item, *FINGERTIPS):
            if name not in allowed.entry_names:
                allowed.entry_names.append(name)
                for row in allowed.entry_values:
                    row.enabled = [*row.enabled, False]
                allowed.entry_values.append(AllowedCollisionEntry(enabled=[False] * len(allowed.entry_names)))
        item_index = allowed.entry_names.index(self.item)
        for name in FINGERTIPS:
            index = allowed.entry_names.index(name)
            allowed.entry_values[index].enabled[item_index] = True
            allowed.entry_values[item_index].enabled[index] = True
        self.apply_scene(allowed_collisions=allowed)
        try:
            self.require_valid_carry_state('退爪起点')
            self.move_straight(retreat, description, simulated=True)
        finally:
            self.apply_scene(allowed_collisions=original)

    def record_released_carton(self, *, pose=None, base_pose=None):
        if self.carton_attached:
            self.apply_scene(attached=[AttachedCollisionObject(link_name=FLANGE, object=CollisionObject(
                id=self.item, operation=CollisionObject.REMOVE))])
            self.carton_attached = False
            self.target_removed = True
        if base_pose is None:
            base_pose = relative(self.poses[BASE], self.poses[self.item] if pose is None else pose)
        self.apply_scene(objects=[collision_box(self.item, self.items[self.item][1], base_pose)])
        self.target_removed = False

    def confirm_tool(self, target, description, tolerance=0.006, *, joint_targets=None, simulated=False):
        settled = None

        def joint_error():
            actual = dict(zip(self.joint_state.name, self.joint_state.position))
            return max(abs(heading_error(target_angle, actual[name]))
                       for name, target_angle in joint_targets.items())

        def ready():
            nonlocal settled
            delta, angle = relative(target, self.poses[FLANGE])
            if (np.linalg.norm(delta) > tolerance or angle.magnitude() > 0.07
                    or (joint_targets and joint_error() > 0.025)):
                settled = None
                return False
            now = (self.get_clock().now().nanoseconds / 1e9) if simulated else self.scene_time
            if settled is None:
                settled = now
            return now - settled >= 0.2

        try:
            self.wait_for(ready, 4.0, f'{description}未到位。', simulated=simulated)
        except RuntimeError as exc:
            delta, angle = relative(target, self.poses[FLANGE])
            detail = f'，关节最大跟踪偏差 {joint_error():.3f} rad' if joint_targets else ''
            raise RuntimeError(f'{exc} 末端偏差 {(1000 * delta).round(1).tolist()} mm，'
                               f'姿态误差 {math.degrees(angle.magnitude()):.1f}°{detail}。') from exc

    def command_gripper(self, position, *, closing=False, simulated=False):
        goal = GripperCommand.Goal()
        goal.command.position = position
        goal.command.max_effort = 10.0
        if closing:
            # Keep the closing command active while contact confirms the grasp and the arm lifts.
            # Cancelling an active gripper goal would replace its target with the measured angle.
            self.grip_goal = self.begin_goal(self.gripper, goal, f'夹紧{ITEM_LABELS[self.item]}')
            self.grip_result = self.grip_goal.get_result_async()
            return
        result = self.send_goal(self.gripper, goal, '打开夹爪', timeout=9.0, simulated=simulated)
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f'夹爪动作失败，读数 {result.result.position:.3f} rad。')
        self.wait_for(lambda: self.fresh_sim_feedback(self.joint_sim_time, self.joint_time)
                      and abs(self.joint_state.position[self.joint_state.name.index(GRIPPER_JOINT)] - position) <= 0.025,
                      2.0, f'夹爪未达到目标开度 {position:.2f} rad。', simulated=simulated)

    def touching_fingers(self, since):
        simulated = self.get_clock().now().nanoseconds / 1e9
        return [finger for finger, (received, stamp) in self.contacts.items()
                if received >= since and -0.003 <= simulated - stamp <= 0.06]

    def touching_both(self, since):
        return all(finger in self.touching_fingers(since) for finger in FINGERTIPS)

    def verify_grip(self, since, height, *, timeout=4.0):
        stable_since = None
        stable_angle = None
        preloaded = False

        def stable():
            nonlocal stable_since, stable_angle, preloaded
            if self.grip_result.done() and self.grip_result.result().status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError('夹紧动作被控制器中止。')
            if not self.touching_both(since) or self.poses[self.item][0][2] < height:
                stable_since = None
                stable_angle = None
                return False
            angle = self.joint_state.position[self.joint_state.name.index(GRIPPER_JOINT)]
            if not preloaded:
                # position 接口不能把 max_effort 当成真实夹紧力限制。接触后只保留
                # 少量闭合余量，避免继续追赶远处闭合目标，把小物块挤出指垫。
                preload = GREEN_CARTON_CONTACT_PRELOAD if self.item == CARTON else GRIP_CONTACT_PRELOAD
                self.command_gripper(min(.95, angle + preload), closing=True)
                preloaded = True
                self.get_logger().info('双侧内指垫已接触，切换为小幅预紧并等待夹持稳定。')
            simulated = self.get_clock().now().nanoseconds / 1e9
            if stable_angle is None or abs(angle - stable_angle) > .003:
                stable_since = simulated
                stable_angle = angle
            return simulated - stable_since >= .35

        try:
            self.wait_for(stable, timeout, '未确认纸箱稳定夹持。')
        except RuntimeError as exc:
            touching = self.touching_fingers(since)
            sides = '、'.join(side for side, finger in zip(('左', '右'), FINGERTIPS)
                             if finger in touching) or '无'
            actual_height = self.poses[self.item][0][2]
            raise RuntimeError(f'{exc} 当前接触侧 {sides}，纸箱高度 {actual_height * 100:.1f} cm，'
                               f'阶段要求 {height * 100:.1f} cm。') from exc

    def survey_workcell(self, required=PICK_STATION_FIXTURES, *, guard=None, nearby=False):
        """从当前位置或多个观察位收集稳定工位标记，直到 required 齐全。"""
        vision = self.perception
        started = self.get_clock().now().nanoseconds / 1e9
        if self.map_navigation:
            # Start collecting local obstacle evidence after the AMCL rotation has finished.
            vision.scan_cells.clear()

        def ready():
            if guard is not None:
                guard()
            now = self.get_clock().now().nanoseconds / 1e9
            scan_ready = -.04 <= now - vision.scan_stamp <= .45
            return (scan_ready and (not self.map_navigation or now - started >= .35)
                    and required <= vision.fixtures.keys())

        def found():
            if ready():
                return True
            now = self.get_clock().now().nanoseconds / 1e9
            if now - started > 0.8:
                self.measured_base()
                self.send_base_speed(angular=.34)
            return False

        if not nearby:
            self.get_logger().info('用雷达检查周围，并搜索取料台和放置孔的视觉标记。')
            try:
                self.wait_for_base_motion(found, 21.0, '原地巡视还缺取料工位标记。', timeout_error=DockUnavailable)
                return
            except (DockUnavailable, LidarMotionBlocked) as exc:
                self.get_logger().info(str(exc))
            finally:
                self.send_base_speed()

        def observe():
            self.wait_for(lambda: self.base_feedback_ready() and self.base_motion[0] < .006 and self.base_motion[1] < .025,
                          3., '换观察位置后底盘未停稳。', simulated=True)
            until = self.get_clock().now().nanoseconds / 1e9 + .85
            self.wait_for(lambda: ready() or self.get_clock().now().nanoseconds / 1e9 >= until,
                          1.2, '换位置后的观测未完成。', simulated=True)
            return ready()

        if observe():
            return
        missing = '、'.join(sorted(required - vision.fixtures.keys()))
        target = next((vision.fixtures[name][0][:2] for name in ('workbench', PLACEMENT_TABLE, 'rack')
                       if name in vision.fixtures), None)
        self.get_logger().info(f'原地还未识别 {missing}，开始换观察位置。')
        if not self.search_fixture_viewpoints(target, observe, missing, guard=guard):
            missing = '、'.join(sorted(required - vision.fixtures.keys())) or '无'
            raise RuntimeError(f'尝试换观察位置后仍未取得完整工位信息。缺少标记 {missing}。')

    def wait_for_pick_observations(self, required=None):
        vision = self.perception
        required = tuple(ITEM_LABELS) if required is None else tuple(required)
        started = self.get_clock().now().nanoseconds / 1e9
        missing = []
        verified = {}
        self.update_workcell_geometry()

        def seen():
            nonlocal missing
            now = self.get_clock().now().nanoseconds / 1e9
            for name in required:
                pose = self.verified_pick_pose(name, started - .10, now)
                if pose is not None:
                    verified[name] = pose
            missing = [ITEM_LABELS[name] for name in required if name not in verified]
            missing.extend(label for name, label in (('workbench_divider', '桌面隔板'), ('supply_bin', '料盒'))
                           if name not in vision.fixtures)
            return not missing or now - started >= 5.0

        self.wait_for(seen, 5.5, '取料相机观测等待超时。', simulated=True)
        self.poses.update(verified)
        for name in required:
            if name in verified:
                continue
            history = vision.object_history.get(name, ())
            recent = [pose for stamp, pose in history if stamp >= started - .10]
            label = ITEM_LABELS[name]
            if not recent:
                self.get_logger().info(f'{label}本次观察未收到有效 RGB-D 标记位姿。')
                continue
            size, table_pose = self.work_surface(BENCH_TOP)
            surface = compose(table_pose, (np.array([0., 0., size[2] / 2]), Rotation.identity()))
            reach, bottom = carton_bounds_in_frame(surface, recent[-1], self.items[name][1])
            upright = relative(surface, recent[-1])[1].apply([0., 0., 1.])[2]
            self.get_logger().info(f'{label}收到 {len(recent)} 帧标记，末帧底面离桌 '
                                   f'{bottom*1000:.1f} mm，平面包络 {(reach*1000).round(1).tolist()} mm，'
                                   f'竖直方向对齐度 {upright:.3f}，稳定检查尚未通过。')
        return missing

    def verified_pick_pose(self, item, since, now):
        table_size, table_pose = self.work_surface(BENCH_TOP)
        table = compose(table_pose, (np.array([0., 0., table_size[2] / 2]), Rotation.identity()))
        expected_bottom = self.fixtures['carton_support'][0][1][2] if item == CARTON else 0.

        def on_table(pose):
            reach, bottom = carton_bounds_in_frame(table, pose, self.items[item][1])
            upright = relative(table, pose)[1].apply([0., 0., 1.])[2] >= .98
            return (np.all(reach <= np.asarray(table_size[:2]) / 2 + .02)
                    and abs(bottom - expected_bottom) <= .022 and upright)

        return self.perception.stable_object_pose(item, since, now, on_table)

    def look_at_pick_surface(self, item=None, side=1.):
        """到站后主动俯视实测桌面，避免近处物块被夹爪遮挡。"""
        self.update_workcell_geometry()
        size, table = self.work_surface(BENCH_TOP)
        target = table[0] + table[1].apply([-.10 * size[0], 0., size[2] / 2 + .07])
        if item is not None and item in self.poses:
            target = self.poses[item][0] + [0., 0., self.items[item][1][2] / 2]
        origin = table[0] + table[1].apply([-.44, -.12 * side, .305])
        origin = relative(self.poses[BASE], (origin, Rotation.identity()))[0]
        target = relative(self.poses[BASE], (target, Rotation.identity()))[0]
        calibration = Path(__file__).parent/'clearpath/room_grasp_camera.urdf.xacro'
        # 保持相机相对工位的视差与距离，停车位变化时也能看到相同的标记。
        observation = camera_look_at_flange(calibration, origin, target)
        self.get_logger().info('取料前转动唯一腕部相机，俯视桌面确认物块顶部标记。')
        self.move_to_tool_pose(compose(self.poses[BASE], observation), '腕部相机俯视取料台')

    def observe_pick_item(self, item):
        if item == YELLOW and self.item == YELLOW:
            # 回到取料台后先重用开局看清两块的整桌视角。
            # 近处的定向视角留作补拍，仍要求取得两帧新的有效观测。
            try:
                self.look_at_pick_surface()
            except ArmPlanUnavailable as exc:
                self.get_logger().info(f'整桌观察姿态不可达，尝试物块视角：{exc}')
            else:
                if not self.wait_for_pick_observations((item,)):
                    return self.poses[item]
        for side in (1., -1.):
            try:
                self.look_at_pick_surface(item, side)
            except ArmPlanUnavailable as exc:
                self.get_logger().info(f'物块观察姿态不可达，尝试另一侧：{exc}')
                continue
            if not self.wait_for_pick_observations((item,)):
                return self.poses[item]
        raise PregraspUnavailable(f'腕部相机换视角后仍未稳定确认{ITEM_LABELS[item]}。')

    def restore_survey_camera(self):
        observation = camera_observation_flange(
            Path(__file__).parent/'clearpath/room_grasp_camera.urdf.xacro')
        self.move_to_tool_pose(compose(self.poses[BASE], observation), '恢复腕部相机工位观察姿态')

    def approach_initial_pick(self):
        """已看清的近处工位优先走实测避障路线；规划失败仍回退到 Nav2。"""
        bench = self.poses.get('workbench')
        nearby = (self.map_navigation and self.perception is not None and bench is not None
                  and np.linalg.norm(relative(self.poses[BASE], bench)[0][:2]) <= 3.0)
        if nearby:
            self.get_logger().info('取料台已在雷达近场范围内，优先检查实测工位的本地避障路线。')
        return self.approach_workcell(nearby=nearby)

    def localize_pick_objects(self, dock):
        rejected = []
        while True:
            self.look_at_pick_surface()
            missing = self.wait_for_pick_observations()
            for item in (YELLOW, CARTON):
                if ITEM_LABELS[item] not in missing:
                    continue
                self.get_logger().info(f'{ITEM_LABELS[item]}顶部标记尚未看清，保持底盘停稳，调整腕部相机视角。')
                try:
                    self.observe_pick_item(item)
                except PregraspUnavailable as exc:
                    self.get_logger().info(str(exc))
                else:
                    missing.remove(ITEM_LABELS[item])
            if not missing:
                break
            if not self.map_navigation or len(rejected) >= 2:
                raise RuntimeError(f"相机未确认{'、'.join(missing)}，停止抓取。")
            rejected.append(dock.world((DOCK_STOP_X, 0.)))
            self.get_logger().warning(f"取料位尚未看清{'、'.join(missing)}，倒回进站点重新观察。")
            self.restore_survey_camera()
            self.back_out_to_staging(dock)
            self.base_start = self.poses[BASE]
            staging_missing = self.wait_for_pick_observations()
            if staging_missing:
                self.get_logger().info(f"进站点仍缺{'、'.join(staging_missing)}，开始选择新的取料观察位置。")
            else:
                self.get_logger().info('已从进站点确认物块和桌面障碍，开始选择不同的取料停靠位。')
            self.base_start = None
            dock = self.approach_workcell(nearby=True, rejected_stops=rejected)
            self.base_start = self.poses[BASE]
        pos, rot = self.poses[CARTON]
        # The narrow pedestal is hidden under the carton. Infer it from the visible carton and its known support shape.
        _, size, support = self.fixtures['carton_support'][0]
        center = pos - np.array([0., 0., (size[2] + self.items[CARTON][1][2]) / 2])
        self.poses['carton_support'] = compose((center, rot), relative(support, (np.zeros(3), Rotation.identity())))
        for name, label in ITEM_LABELS.items():
            x, y, z = relative(self.poses[BASE], self.poses[name])[0]
            self.get_logger().info(f'RGB-D 测到{label}相对底盘位置 ({x:.3f}, {y:.3f}, {z:.3f}) m。')
        return dock

    def run(self):
        """执行两个物体的完整任务，并在 map_pick 模式下返回起点。"""
        # 阶段 1：确认所有反馈和控制器就绪，任一关键链路缺失都不启车。
        if self.map_navigation:
            self.get_logger().info('等待 Husky 里程计和关节状态。Gazebo 中需要生成小车并保持仿真运行。')
        try:
            self.wait_for(lambda: not self.missing_feedback(), 45.0 if self.map_navigation else 10.0,
                          '工位反馈超时。')
        except RuntimeError as exc:
            raise RuntimeError(f"工位反馈超时。{'；'.join(self.missing_feedback())}。") from exc
        self.get_logger().info('已收到里程计和关节反馈。' if self.perception is not None
                               else '已收到 Gazebo 工位位姿和 Clearpath 关节状态。')
        self.wait_for(lambda: (all(client.service_is_ready() for client in
                                   (self.scene_client, self.ik_client, self.cartesian_client, self.state_validity))
                               and all(client.server_is_ready() for client in
                                       (self.move_group, self.execute, self.arm, self.gripper))),
                      30.0 if self.map_navigation else 10.0,
                      'MoveIt 或夹爪控制器未就绪，请确认 Gazebo 和「启动 Kinova MoveIt」正在运行。')
        home = None
        if self.map_navigation:
            # 阶段 2：保存 map 坐标中的起点，供任务完成后返回。
            self.wait_for_navigation()
            position, rotation = self.start_odom_pose
            home = self.map_goal(position[:2], yaw_of(rotation), self.map_from_odom())
            point = home.pose.pose.position
            self.get_logger().info(f'已记录本轮起点 ({point.x:.3f}, {point.y:.3f}) m 和车头朝向。')
        if self.perception is not None:
            observation = camera_observation_flange(
                Path(__file__).parent/'clearpath/room_grasp_camera.urdf.xacro')
            self.base_start = self.poses[BASE]
            self.move_to_tool_pose(compose(self.poses[BASE], observation), '将唯一腕部相机摆到观察姿态')
            self.base_start = None
            self.survey_workcell()
        # 阶段 3：到取料台，使用 RGB-D 精确测量绿箱、黄块和桌面障碍。
        pick_dock = self.approach_initial_pick()
        self.base_start = self.poses[BASE]
        observed_target = None
        if self.perception is not None:
            self.command_gripper(0.0, simulated=True)
            pick_dock = self.localize_pick_objects(pick_dock)
            observed_target = self.poses[CARTON]
        self.update_workcell_geometry()
        for item, support in ((CARTON, PICK_SUPPORT), (YELLOW, BENCH_TOP)):
            size, pose = self.work_surface(support)
            top = compose(pose, (np.array([0., 0., size[2] / 2]), Rotation.identity()))
            center, turn = relative(top, self.poses[item])
            _, bottom = carton_bounds_in_frame(top, self.poses[item], self.items[item][1])
            tolerance = 0.022 if self.perception is not None else 0.012
            if (np.any(np.abs(center[:2]) > np.asarray(size[:2]) / 2)
                    or abs(bottom) > tolerance or turn.apply([0, 0, 1])[2] < 0.98):
                raise RuntimeError(f'{ITEM_LABELS[item]}未在取料支撑面上，请复位后再运行。')
        # 阶段 4：抓绿箱并放入孔中；预抓取不可达时会倒车换停车位。
        since, pick_dock = self.pick_with_dock_recovery(pick_dock, observed_target=observed_target)
        pick_dock = self.place_with_dock_recovery(since, pick_dock)

        # 阶段 5：切换验收对象，抓黄块并运往货架中层。
        self.item = YELLOW
        self.contacts.clear()
        self.floor_contact = -math.inf
        self.support_contact = ('rack', 'middle_shelf')
        since, pick_dock = self.pick_with_dock_recovery(pick_dock)
        rack_dock = self.transport_to_rack(since, pick_dock)
        rack_dock = self.place_with_dock_recovery(since, rack_dock, on_rack=True)
        if home is not None:
            # 阶段 6：收纳机械臂，倒出货架后返回记录的起点。
            self.return_to_start(home, rack_dock)
        suffix = '底盘已回到起点。' if home is not None else ''
        self.get_logger().info(f'自主抓放完成。绿箱位于放置孔，黄块位于货架中层。{suffix}')

    def pick_with_dock_recovery(self, dock, *, observed_target=None):
        """抓取预规划不可达时，安全倒出并换停车位，最多三轮。"""
        rejected = []
        for attempt in range(3):
            try:
                return self.pick_current_item(observed_target=observed_target), dock
            except PregraspUnavailable as exc:
                if not self.map_navigation or attempt == 2:
                    raise
                # No pregrasp trajectory was executed. Keep the arm where it was while backing out.
                target = relative(self.poses[BASE], self.poses[FLANGE])
                self.record_workcell()
                self.require_valid_carry_state('换取料位前的机械臂姿态')

                def arm_held():
                    self.require_stowed_arm(target)

                rejected.append(dock.world((DOCK_STOP_X, 0.)))
                self.get_logger().warning(f'{exc} 保持当前机械臂姿态，倒车换取料位后重新规划。')
                self.back_out_to_staging(dock, arm_held)
                dock = self.approach_workcell(nearby=True, guard=arm_held, rejected_stops=rejected, pick_item=self.item)
                self.base_start = self.poses[BASE]
                observed_target = None

    def pick_current_item(self, *, observed_target=None):
        """执行当前物体的预抓取、直线接近、双指闭合、接触验证和抬升。"""
        label = ITEM_LABELS[self.item]
        if observed_target is None:
            self.command_gripper(0.0, simulated=self.perception is not None)
        target = self.poses[self.item] if observed_target is None else observed_target
        if self.perception is not None and observed_target is None:
            target = self.observe_pick_item(self.item)
        self.poses[self.item] = target
        self.record_workcell()
        carton, rotation = target
        rest_height = float(carton[2])
        if rotation.apply([0, 0, 1])[2] < 0.98:
            raise RuntimeError(f'{label}已经倾倒，无法从侧面夹取。')
        grasp = side_grasp_pose((carton, rotation))
        tool = grasp[1]
        forward = tool.apply([0, 0, 1])
        approach = grasp[0] - 0.080 * forward, tool
        clearance = approach[0] + np.array([0., 0., .10]), tool
        self.get_logger().info(f'MoveIt 开始规划{label}的预抓取。')
        try:
            pregrasp_joints = self.move_to_tool_pose(clearance, '避障移动到预抓取点上方', seed_angles=APPROACH_SEED,
                                                    verify_execution=True)
            self.confirm_tool(clearance, '预抓取上方', tolerance=.012,
                              joint_targets=pregrasp_joints, simulated=True)
            # 先在桌边上方完成姿态调整，再垂直下降，避免关节空间转姿途中指垫扫过桌沿。
            self.move_straight(approach, '垂直下降到预抓取点', simulated=True)
        except ArmPlanUnavailable as exc:
            raise PregraspUnavailable(str(exc)) from exc
        self.confirm_tool(approach, '预抓取', tolerance=0.012, simulated=True)
        try:
            self.move_straight(grasp, f'沿水平方向接近{label}')
        except IncompleteCartesianPath as exc:
            if not self.map_navigation:
                raise
            # 水平接近未执行。先沿已到达的预抓取线抬回桌面上方，再换取料位。
            self.move_straight(clearance, '水平接近失败后抬回预抓取上方', simulated=True)
            self.confirm_tool(clearance, '换取料位前抬回预抓取上方', tolerance=.012, simulated=True)
            raise PregraspUnavailable(str(exc)) from exc
        self.confirm_tool(grasp, '侧向抓取')
        if np.linalg.norm(self.poses[self.item][0] - carton) > 0.008:
            raise RuntimeError('接近时纸箱发生明显位移，已停止闭合。')

        closing_started = time.monotonic()
        self.command_gripper(GRIP_CLOSE_ANGLE, closing=True)
        self.verify_grip(closing_started, rest_height - 0.007, timeout=9.0)
        if self.perception is not None:
            self.grasp_reference = self.grasp_feedback = None
            self.sensor_grip = relative(self.poses[FLANGE], self.poses[self.item])
            self.grip_observed = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info('已确认双侧稳定接触，保持预紧，先竖直抬离支座。')
        self.apply_scene(objects=[CollisionObject(id=self.item, operation=CollisionObject.REMOVE)])
        self.target_removed = True
        self.lift_carton(closing_started, rest_height)
        attached = collision_box(self.item, self.items[self.item][1], relative(self.poses[FLANGE], self.poses[self.item]), FLANGE)
        self.apply_scene(attached=[AttachedCollisionObject(link_name=FLANGE, object=attached,
                                                          touch_links=list(FINGERTIPS))])
        self.target_removed = False
        self.carton_attached = True
        self.picked = True
        height = 100 * (self.poses[self.item][0][2] - rest_height)
        self.get_logger().info(f'已抓起{label}，Gazebo 实测抬升 {height:.1f} cm。')
        return closing_started

    def require_stowed_arm(self, target):
        if not self.fresh_sim_feedback(self.joint_sim_time, self.joint_time):
            raise TransportFeedbackStale('运输姿态的关节反馈过期，底盘已停止。')
        actual = relative(self.poses[BASE], self.poses[FLANGE])
        error, tilt = relative(target, actual)
        distance, angle = np.linalg.norm(error), tilt.magnitude()
        if distance > 0.02 or angle > 0.10:
            raise RuntimeError(f'机械臂偏离运输姿态 {distance * 1000:.1f} mm、'
                               f'{math.degrees(angle):.1f}°，底盘已停止。')

    def stow_carton_for_transport(self, since):
        """把已抓物体收到底盘上方，并生成运输期间的掉落/姿态守护器。"""
        held = relative(self.poses[FLANGE], self.poses[self.item])
        holding = self.carrying_guard(since, held)
        inverse_grip = relative(held, (np.zeros(3), Rotation.identity()))
        base = self.poses[BASE]
        pos, rot = self.poses[self.item]
        label = ITEM_LABELS[self.item]
        center = compose(base, (np.array([0.38, 0., 0.]), Rotation.identity()))[0]
        center[2] = pos[2]
        stowed = compose((center, rot), inverse_grip)
        self.get_logger().info(f'收回机械臂，将{label}移到底盘上方的运输位。')
        self.require_valid_carry_state()
        tip, tool = self.poses[FLANGE]
        withdrawn = tip + tool.apply([0., 0., -0.11]), tool
        targets = ((withdrawn, '退出工位桌边'), (stowed, f'收回{label}'))
        for target, description in targets:
            self.move_free_with_carton(target, description, holding)
        stowed_on_base = relative(base, stowed)

        def transport_guard():
            holding()
            self.require_stowed_arm(stowed_on_base)
            reach, _ = carton_bounds_in_frame(self.poses[BASE], self.poses[self.item], self.items[self.item][1])
            if np.any(reach > [0.49, 0.32]):
                raise RuntimeError(f'{label}超出底盘运输范围，底盘已停止。')

        transport_guard()
        return stowed_on_base, transport_guard

    def transport_to_rack(self, since, pick_dock):
        """倒出取料台，搜索货架，然后导航并精停到货架背面。"""
        _, transport_guard = self.stow_carton_for_transport(since)
        self.get_logger().info('Husky 夹持黄色方块，倒出工位并绕行至货架后侧。')
        self.back_out_to_staging(pick_dock, transport_guard)
        if self.perception is not None and 'rack' not in self.perception.fixtures:
            self.get_logger().info('已进入搬运阶段，寻找货架标记。')
            self.survey_workcell({'rack'}, guard=transport_guard, nearby=True)
        rack_dock = self.approach_workcell(behind_rack=True, guard=transport_guard)
        self.base_start = self.poses[BASE]
        self.record_workcell()
        return rack_dock

    def clear_rack_for_return(self, target, guard):
        # Avoid handing the initial turn around the shelf to two planners with different footprints.
        frame = DockFrame(np.zeros(2), 0.)

        def base_pose():
            guard()
            return self.measured_base()

        for attempt in range(3):
            self.update_workcell_geometry()
            obstacles = frame.obstacles(self.navigation_boxes())
            padded = [(center, size + ROUTE_PADDING) for center, size in obstacles]
            position, yaw = base_pose()
            local_goal, _ = relative(self.map_from_odom(), target)
            home = local_goal[:2]
            stage = home
            if not clear_segment(home, home, padded):
                # A start pose can fit the chassis without leaving room for a full turn.
                offsets = ((-.50, 0.), (.50, 0.), (0., -.50), (0., .50),
                           (-.50, -.50), (-.50, .50), (.50, -.50), (.50, .50))
                stages = [home + offset for offset in offsets if clear_segment(home + offset, home + offset, padded)]
                if not stages:
                    return
                stage = min(stages, key=lambda point: math.dist(point, home) + .25 * math.dist(point, position))
            try:
                route = grid_route(position, tuple(stage), padded, yaw)
                waypoints = route[:-1] if stage is home else route
                if waypoints:
                    self.get_logger().info('按近场避障路线先绕出货架区域。')
                    self.wait_for_base_feedback(require_arm=True)
                # Keep the planner's extra clearance as room for tracking error at each corner.
                for waypoint in waypoints:
                    self.follow_grid_waypoint(base_pose, waypoint, obstacles, .025)
                return
            except DockStartBlocked:
                if attempt < 2:
                    self.drive_to_turn_space(frame, guard, ())
                    continue
                raise
            except (DockAdvanceBlocked, LidarMotionBlocked) as exc:
                if attempt == 2:
                    raise
                self.get_logger().warning(f'{exc} 刷新雷达后重新规划返程出口。')
            finally:
                self.send_base_speed()
            self.wait_for_base_feedback(require_arm=True)

    def return_to_start(self, goal, rack_dock):
        """收纳机械臂，先退出货架近场，再用 Nav2 返回记录的地图起点。"""
        self.get_logger().info('黄块已落位，收回空夹爪后返回起点。')
        stow = ElementTree.parse(ROBOT_SEMANTICS).find(f'group_state[@name="stow"][@group="{GROUP}"]')
        if stow is None:
            raise RuntimeError('缺少机械臂收纳姿态，底盘已停车。')
        angles = {joint.get('name'): float(joint.get('value')) for joint in stow.findall('joint')}
        self.move_to_arm_joints([angles[name] for name in ARM_JOINTS], '返程前收回机械臂')
        self.require_valid_carry_state('返程前的机械臂姿态')
        arm_pose = self.perception.flange.pose(angles)

        def arm_stowed():
            self.require_stowed_arm(arm_pose)

        self.wait_for_base_feedback(require_arm=True)
        arm_stowed()
        self.back_out_to_staging(rack_dock, arm_stowed)
        point, rotation = goal.pose.pose.position, goal.pose.pose.orientation
        target = np.array([point.x, point.y, point.z]), Rotation.from_quat(
            [rotation.x, rotation.y, rotation.z, rotation.w])
        try:
            self.clear_rack_for_return(target, arm_stowed)
            local_exit = True
        except (DockUnavailable, DockAdvanceBlocked, LidarMotionBlocked) as exc:
            local_exit = False
            self.get_logger().warning(f'{exc} 由 Nav2 使用实时代价地图重新规划整个返程。')
        self.wait_for_base_feedback(require_arm=True)

        def base_pose():
            arm_stowed()
            return self.measured_base()

        local_goal, _ = relative(self.map_from_odom(), target)
        position, _ = base_pose()
        self.update_workcell_geometry()
        obstacles = DockFrame(np.zeros(2), 0.).obstacles(self.navigation_boxes())
        returned_locally = False
        if (local_exit and math.dist(position, local_goal[:2]) <= 1.25
                and clear_segment(position, local_goal[:2], obstacles)):
            self.get_logger().info('起点附近的通道可通行，低速精停。')
            try:
                self.follow_grid_waypoint(base_pose, local_goal[:2], obstacles, .025, motion_scale=.50)
                returned_locally = True
            except (DockAdvanceBlocked, LidarMotionBlocked) as exc:
                self.get_logger().warning(f'{exc} 改由 Nav2 重新规划返程。')
            finally:
                self.send_base_speed()
        if not returned_locally:
            self.get_logger().info('已倒出货架工位，Nav2 开始规划返程。')
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            try:
                self.set_nav_drive(True)
                result = self.send_goal(self.navigator, goal, '导航返回起点', timeout=180., simulated=True,
                                        guard=arm_stowed)
                if result.status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError(f'返程导航未到达起点（动作状态 {result.status}）。')
            finally:
                self.set_nav_drive(False)
                self.send_base_speed()
                self.cancel_active_navigation()

        self.confirm_return_pose(target, arm_stowed)

    def confirm_return_pose(self, target, guard):
        """根据 AMCL 最新变换验收返程位置/朝向，小偏差可低速修正。"""
        def base_pose():
            guard()
            return self.measured_base()

        def stopped():
            guard()
            return self.base_feedback_ready() and self.base_motion[0] < .006 and self.base_motion[1] < .025

        self.wait_for_base_feedback(require_arm=True)
        # AMCL can update its map projection during a turn. Recheck both axes after stopping.
        for corrections in range(6):
            self.wait_for(stopped, 3., '返程后底盘未停稳。', simulated=True)
            local_goal, odom_rotation = relative(self.map_from_odom(), target)
            position, yaw = base_pose()
            distance = math.dist(position, local_goal[:2])
            target_yaw = yaw_of(odom_rotation)
            yaw_error = abs(heading_error(target_yaw, yaw))
            if distance <= RETURN_POSITION_TOLERANCE and yaw_error <= RETURN_YAW_TOLERANCE:
                self.get_logger().info(f'返程验收通过。位置误差 {distance * 100:.1f} cm，'
                                       f'朝向误差 {math.degrees(yaw_error):.1f}°。')
                return
            if corrections == 5:
                break
            if RETURN_POSITION_TOLERANCE < distance <= .35:
                self.update_workcell_geometry()
                obstacles = DockFrame(np.zeros(2), 0.).obstacles(self.navigation_boxes())
                if clear_segment(position, local_goal[:2], obstacles):
                    self.get_logger().info(f'地图定位更新后仍偏离起点 {distance * 100:.1f} cm，低速微调。')
                    try:
                        self.follow_grid_waypoint(base_pose, local_goal[:2], obstacles, .025, motion_scale=.50)
                    finally:
                        self.send_base_speed()
                    continue
            if yaw_error > RETURN_YAW_TOLERANCE:
                self.get_logger().info(f'返程车头偏差 {math.degrees(yaw_error):.1f}°，按最新定位低速对准。')
                if not self.turn_camera_toward(target_yaw, guard, tolerance=.025):
                    raise RuntimeError('已到起点附近，但车头未能对准起始方向。')
        raise RuntimeError(f'底盘未回到起点允许范围。位置误差 {distance * 100:.1f} cm，'
                           f'朝向误差 {math.degrees(yaw_error):.1f}°。')

    def stop(self):
        self.send_base_speed()
        self.base_start = None
        def await_cancel(future):
            executor = getattr(self, 'control_executor', None)
            if executor is None:
                rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
            else:
                executor.spin_until_future_complete(future, timeout_sec=2.0)
        if self.active_goal is not None:
            await_cancel(self.active_goal.cancel_goal_async())
        if not self.picked and self.grip_goal is not None and not self.grip_result.done():
            await_cancel(self.grip_goal.cancel_goal_async())
        if ((self.target_removed or (self.carton_attached and not self.picked))
                and self.fresh_sim_feedback(self.base_pose_sim_time, self.scene_time)
                and self.scene_client.service_is_ready()):
            self.record_released_carton()


def main():
    parser = ArgumentParser()
    parser.add_argument('mode', choices=('pick', 'sense_pick', 'map_pick'), nargs='?', default='pick')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.SIGTERM)
    node = CartonPick(sensor_mode=args.mode != 'pick', map_navigation=args.mode == 'map_pick')
    try:
        node.run()
    except (RuntimeError, ValueError) as exc:
        node.get_logger().error(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if rclpy.ok():
            try:
                node.stop()
            except RuntimeError as exc:
                node.get_logger().warning(str(exc))
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
