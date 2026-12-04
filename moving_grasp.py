"""侧方移动抓取控制器。

目标是让 Husky 从绿块旁边经过时不停车，Kinova 同时生成反向补偿，
使夹爪相对地面上的绿块近似静止。控制分为五段：

1. 底盘起步时展开机械臂。
2. 夹爪在物体外侧稳定，消除轨迹跟踪滞后。
3. 边走边插入，腕部 RGB-D 每帧更新绿块中心。
4. 左右内侧高摩擦夹垫都持续接触后才承认夹紧。
5. 底盘保持前进，机械臂缓慢抬升并验证绿块真的离开箱面。
6. room_search 模式平缓换向，低速倒车时收臂，随后携物导航返回任务起点。

本文件不负责在大地图中寻物；粗位姿由 room_search.py 传入。
"""
from bisect import bisect_right
from collections import deque
from itertools import product
import math
import time
from pathlib import Path

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (AttachedCollisionObject, Constraints,
                             JointConstraint, MoveItErrorCodes, RobotState)
from moveit_msgs.srv import GetCartesianPath
import numpy as np
from rclpy.duration import Duration
from rclpy.action import ActionClient
from ros_gz_interfaces.msg import Contacts
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from pick_carton import (APPROACH_SEED, ARM_JOINTS, ArmPlanUnavailable, BASE, FINGERTIPS, FLANGE, GROUP, MODEL,
                         PAD_REACH, POSE_TOPIC, YELLOW, CartonPick, collision_box,
                         pose_message)
from mapping_sensors import MAP_FRAME, NAV_HANDOFF_SERVICE, NAV_HANDOFF_TOPIC, NAV_READY_QOS, NAV_TAKEOVER_SERVICE
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from workcell_perception import GreenBlockFeedback, compose, relative, stamp_seconds, yaw_of


PASS_SPEED = .040  # m/s；给关节控制器保留移动中闭爪的跟踪余量。
# 夹爪接近物块时会遮住底盘腕部相机。在遮挡前用多帧建立目标锁定，
# 之后由底盘里程计继续把锁定的世界坐标补偿到闭爪时刻。
VISUAL_LOCK_HOLD = 8.0
# 起步前已用两帧做过静态确认；行驶中再收到两帧一致的 RGB-D
# 位置就足以建立动态锁定。不要因夹爪在第三帧前遮挡相机而错过抓取。
MIN_SERVO_FRAMES = 2
# 固定腕部相机只用前三帧锁定；腕部相机在顶面充分可见时持续更新，
# 避免轮式里程计漂移被永久锁进目标位置。
VISUAL_SERVO_LOCK_FRAMES = 3
# The simulated joint limit is 0.96 rad and the SRDF closed pose is 0.85 rad.
# Keeping a little more position error after contact lets the controller hold
# its full permitted effort while the arm lifts the block.
# 0.96 rad 的机械极限会把这个 45 g 小物块从夹垫中向上挤出。
# 留 0.01 rad 的顺应量，既能保持接触，又不会在抬升时产生“弹飞”。
MOVING_GRIP_CLOSE = .95
LIFT_TARGET = .080
LIFT_CAPTURE = .050
LIFT_MINIMUM = .035
STOW_REVERSE_SPEED = .030
STOW_REVERSE_LIMIT = 2.0
LANE_OFFSET = .60
LANE_PREPARATION_LIMIT = .08
GRIP_PADS = tuple(f'arm_0_gripper_{side}_carton_pad' for side in ('left', 'right'))
GRIP_FINGERS = tuple(f'arm_0_gripper_{side}_finger_prox_link' for side in ('left', 'right'))


def longitudinal_integral(bias, error, forward, dt):
    """消除沿夹爪闭合方向的稳态跟踪偏差，限制在 20mm 内。"""
    amount = float(np.dot(bias, forward)) + 1.5 * float(np.dot(error, forward)) * dt
    return forward * np.clip(amount, -.020, .020)


def insertion_target(aim, pregrasp_offset, elapsed, aligned_time, approach_time):
    """追踪误差以当前插入进度为准，不能把尚未走完的插入行程当成落后。"""
    progress = float(np.clip((elapsed-aligned_time)/(approach_time-aligned_time), 0., 1.))
    return aim + (1.-progress)*pregrasp_offset


def rolling_entry_geometry(base, target):
    """在预先规划的抓取车道内交接，不能只凭离目标够近就接管。"""
    point, rotation = relative(target, base)
    # 与接管后的车道控制使用同一坐标系，并留出切换服务期间的横向余量。
    return (.92 < -point[0] < 1.30 and abs(point[1] + LANE_OFFSET) <= LANE_PREPARATION_LIMIT - .01
            and abs(yaw_of(rotation)) < .09)


def rebased_phase_time(stamp, deployment_time, preparation_shift):
    """准备期间车已前进：完整保留展开动作，并保持后续抓取阶段的空间位置。"""
    if not 0. <= preparation_shift < deployment_time:
        raise RuntimeError('连续进场准备已耗尽机械臂展开距离。')
    if stamp <= deployment_time:
        return stamp*(deployment_time-preparation_shift)/deployment_time
    return stamp-preparation_shift


def home_alignment_ready(home, base, motion):
    """仅在原点近场且已低速时交给精停；仍须随后完成原有位置/朝向验收。"""
    delta,_ = relative(home,base)
    return np.linalg.norm(delta[:2]) < .14 and motion[0] < .02 and motion[1] < .12


def reverse_stand_envelope(stand, distance):
    """倒车时工位相对底盘向前移动，包围整个收臂区间内的工位碰撞体。"""
    corners = np.array(list(product(*[(-size/2, size/2) for size in (.56, .56, .53)])))
    corners = stand[0] + stand[1].apply(corners)
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    upper[0] += distance
    padding = np.array([.025, .080, 0.])
    return upper-lower+2*padding, ((lower+upper)/2, Rotation.identity())


class MovingGrasp(CartonPick):
    """复用 CartonPick 的 MoveIt、底盘和仿真反馈接口，实现一次直线移动抓取。"""
    def __init__(self):
        super().__init__(sensor_mode=True, map_navigation=True, marker_images=False)
        self.item = YELLOW
        self.height = None
        self.sim_grasp = None
        self.sim_stand = None
        self.create_subscription(TFMessage, POSE_TOPIC, self.on_object_pose, qos_profile_sensor_data)

        calibration = Path(__file__).resolve().parent / 'clearpath/room_grasp_camera.urdf.xacro'
        self.wrist_feedback = GreenBlockFeedback(
            self.perception, calibration, sensor_name='room_wrist_rgbd', flange_history=self.flange_history)
        self.block_feedback = self.wrist_feedback
        self.wrist_observations = 0
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        topic = '/husky_training/rgbd'
        self.create_subscription(CameraInfo, topic + '/camera_info', self.wrist_feedback.on_info, latest)
        for depth, suffix in ((False, '/image'), (True, '/depth_image')):
            self.create_subscription(Image, topic + suffix,
                                     lambda msg, depth=depth: self.on_wrist_image(msg, depth), latest)
        self.arm_topic = self.create_publisher(
            JointTrajectory, '/a200_0000/arm_0_joint_trajectory_controller/joint_trajectory', 1)
        self.pad_contacts = {}
        self.prepass_visual_confirmed = False
        self.handoff_wall_started = None
        self.return_home = None
        self.rolling_timer = None
        self.rolling_error = None
        self.rolling_guard = None
        self.return_handoff_pending = False
        self.return_handoff_state = None
        self.nav_handoff = self.create_client(SetBool, NAV_HANDOFF_SERVICE)
        self.nav_takeover = self.create_client(SetBool, NAV_TAKEOVER_SERVICE)
        self.approach_timer = None
        self.approach_error = None
        self.rolling_entry = False
        self.entry_visual_lock = None
        self.create_subscription(String, NAV_HANDOFF_TOPIC, self.on_return_handoff, NAV_READY_QOS)
        # room_search 使用普通 Nav2 action，map_pick 的专用 action 不在这个入口启动。
        self.navigator.destroy()
        self.navigator = ActionClient(self, self.nav_action, '/navigate_to_pose')
        self.create_subscription(Contacts, '/husky_pick/yellow_contacts', self.on_pad_contacts,
                                 qos_profile_sensor_data)

    def on_wrist_image(self, message, depth):
        previous = self.wrist_feedback.observation
        self.wrist_feedback.reference = (previous[1] if previous is not None
                                         else self.block_feedback.reference)
        self.wrist_feedback.max_offset = self.block_feedback.max_offset
        self.wrist_feedback.on_image(message, depth=depth)
        observed = self.wrist_feedback.observation
        if observed is not None and (previous is None or observed[0] > previous[0]):
            self.wrist_observations += 1
            if self.wrist_observations == 1:
                self.get_logger().info('唯一腕部 RGB-D 已识别绿块，使用图像时刻的关节位姿转换位置。')

    def on_pad_contacts(self, message):
        """记录绿块与左/右内侧夹垫的最新 Gazebo 接触时刻。"""
        received = time.monotonic()
        simulated = self.get_clock().now().nanoseconds / 1e9
        for contact in message.contacts:
            names = (contact.collision1.name, contact.collision2.name)
            if not any(YELLOW in name for name in names):
                continue
            for pad in GRIP_PADS:
                if any(pad in name for name in names):
                    self.pad_contacts[pad] = received, simulated

    def touching_both_pads(self, since):
        """只有两个内侧夹垫都在本次闭爪后接触过物体才返回 True。"""
        now = self.get_clock().now().nanoseconds / 1e9
        return all(received >= since and -.003 <= now-stamp <= .15
                   for received, stamp in (self.pad_contacts.get(pad, (-math.inf, -math.inf))
                                           for pad in GRIP_PADS))

    def on_object_pose(self, message):
        """用同帧仿真反馈验收夹持，并为载物收臂建立碰撞模型。"""
        poses = {}
        for pose in message.transforms:
            name = pose.child_frame_id
            if name not in (YELLOW, MODEL, FLANGE, 'search_target') or name in poses:
                continue
            p, q = pose.transform.translation, pose.transform.rotation
            poses[name] = np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])
        if YELLOW in poses:
            self.height = poses[YELLOW][0][2]
        if {MODEL, FLANGE, YELLOW} <= poses.keys():
            block = relative(poses[MODEL], poses[YELLOW])
            held = relative(poses[FLANGE], block)
            self.sim_grasp = self.get_clock().now().nanoseconds / 1e9, held, block
        if {MODEL, 'search_target'} <= poses.keys():
            self.sim_stand = relative(poses[MODEL], poses['search_target'])

    def fresh_grasp(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.sim_grasp is not None and 0. <= now - self.sim_grasp[0] <= .25:
            return self.sim_grasp
        return None

    def confirmed_block(self):
        previous, current = self.block_feedback.previous, self.block_feedback.observation
        if previous is None or current is None:
            return False
        age = self.get_clock().now().nanoseconds/1e9-current[0]
        return (0. <= age < .45 and 0. < current[0]-previous[0] < .50
                and np.linalg.norm(current[1]-previous[1]) < .020)

    def entry_ready(self, target):
        # 车道几何合格前，腕部相机可能已经从较开阔的角度看清绿块。
        # 保留两帧一致的里程计坐标，在进入直线段时仍可使用，且限制有效时长。
        now = self.get_clock().now().nanoseconds / 1e9
        if self.confirmed_block():
            first, latest = self.block_feedback.previous, self.block_feedback.observation
            self.entry_visual_lock = latest[0], (first[1] + latest[1]) / 2
        lock = self.entry_visual_lock
        has_entry_lock = (lock is not None and 0. <= now - lock[0] <= 3.5
                          and np.linalg.norm(lock[1] - target[0]) < .12)
        return (self.base_feedback_ready() and self.joint_state is not None
                and self.fresh_sim_feedback(self.joint_sim_time, self.joint_time)
                and .015 < self.base_forward_speed <= .20 and self.base_motion[1] < .08
                and rolling_entry_geometry(self.poses[BASE], target) and has_entry_lock
                and self.nav_takeover.service_is_ready() and self.arm.server_is_ready()
                and self.move_group.server_is_ready() and self.ik_client.service_is_ready()
                and self.cartesian_client.service_is_ready() and self.gripper.server_is_ready())

    def begin_approach_motion(self, target):
        self.rolling_entry = True
        self.base_start = None
        self.approach_started = self.get_clock().now().nanoseconds/1e9
        self.approach_last = self.approach_started
        self.approach_speed = float(self.base_forward_speed)
        line = target[0]-target[1].apply([0., LANE_OFFSET, 0.]), target[1]
        def tick():
            try:
                if not self.base_feedback_ready() or not self.fresh_sim_feedback(self.joint_sim_time, self.joint_time):
                    raise RuntimeError('连续进场时里程计或机械臂反馈过期。')
                now = self.get_clock().now().nanoseconds/1e9
                offset, turn = relative(line, self.poses[BASE])
                heading = yaw_of(turn)
                elapsed = now - self.approach_started
                if abs(offset[1]) > LANE_PREPARATION_LIMIT or abs(heading) > .12 or elapsed > 8.:
                    raise RuntimeError(f'连续进场准备超出车道范围或时间窗口。'
                                       f'横向 {100*offset[1]:+.1f} cm，朝向 {math.degrees(heading):+.1f}°，'
                                       f'已用 {elapsed:.2f} 秒。')
                step = float(np.clip(now-self.approach_last, 0., .1))
                self.approach_last = now
                self.approach_speed = max(PASS_SPEED, self.approach_speed-.12*step)
                angular = float(np.clip(-1.8*heading-1.2*offset[1], -.12, .12))
                self.send_base_speed(self.approach_speed, angular)
            except RuntimeError as exc:
                self.approach_error = exc
                self.send_base_speed()
                self.approach_timer.cancel()
        self.approach_timer = self.create_timer(.04, tick)
        self.get_logger().info('远距离路线已直接进入抓取车道，行进中接管并平顺降至抓取速度。')

    def end_approach_motion(self):
        if self.approach_timer is not None:
            self.approach_timer.cancel()
            self.destroy_timer(self.approach_timer)
            self.approach_timer = None

    def run(self, target, *, return_home=None):
        """
        执行一次移动抓取。

        target 是 learning_odom 中的绿块粗位姿。起步前允许腕部相机更新一次，
        行驶中则由 pass_and_pick() 持续视觉伺服。
        """
        self.return_home = return_home
        rolling_center = None
        self.wait_for(lambda: self.nav_drive.service_is_ready() and self.ik_client.service_is_ready()
                      and self.cartesian_client.service_is_ready()
                      and self.move_group.server_is_ready()
                      and self.arm.server_is_ready() and self.gripper.server_is_ready() and self.height is not None,
                      20., '移动抓取的控制器或物块反馈未就绪。')
        if self.rolling_entry:
            self.wait_for(lambda: self.base_feedback_ready()
                          and .025 < self.base_forward_speed <= .045
                          and abs(math.remainder(yaw_of(self.poses[BASE][1])-yaw_of(target[1]),2*math.pi))<.05,
                          3., '连续进场未稳定到抓取速度和朝向。', simulated=True)
            if self.confirmed_block():
                rolling_center = (self.block_feedback.previous[1]+self.block_feedback.observation[1])/2
            else:
                # 只有通过 entry_ready 的交接才会走到这里。后续执行仍持续使用腕部反馈。
                rolling_center = self.entry_visual_lock[1]
        else:
            try:
                self.set_nav_drive(False)
            except RuntimeError:
                self.set_nav_drive(False)
            self.wait_for_base_feedback(require_arm=True)
        center, rotation = target
        if rolling_center is not None:
            center = rolling_center.copy()
        self.block_feedback.reference = center
        self.block_feedback.max_offset = .23
        if not self.rolling_entry:
            self.wait_for(lambda: self.base_motion[0] < .006 and self.base_motion[1] < .025,
                          3., '车道入口未停稳。', simulated=True)
            self.base_start = self.poses[BASE]
            self.get_logger().info('已按车道方向抵达入口，保持底盘位姿准备抓取。')
        # 不必完全张开夹爪，但也不能过早收到 0.28 rad：实测会让
        # 指尖外壳在闭爪前先推动 46 mm 宽的绿块。0.18 rad 是通道余量和
        # 闭合行程之间的折中，比原来 0.10 rad 仍少走 0.08 rad。
        self.command_gripper(.18, simulated=True)

        # 单相机没有侧视辅助兜底：先取得两帧一致的腕部观测，再允许起步。
        if rolling_center is None:
            self.wait_for(self.confirmed_block, 3.0, '唯一腕部相机未确认绿块，保持停车。', simulated=True)
            point = (self.block_feedback.previous[1] + self.block_feedback.observation[1]) / 2
        else:
            point = rolling_center
        offset = (1000 * (point - target[0])).round(1).tolist()
        center = point
        target = center, rotation
        self.block_feedback.reference = center
        self.prepass_visual_confirmed = True
        self.get_logger().info(f'起步前唯一腕部相机已确认绿块中心，修正 {offset} mm。')
        self.block_feedback.max_offset = .18
        x, y, _ = relative(self.poses[BASE], target)[0]
        # Extra longitudinal distance is consumed by the rolling deployment.
        if not (.68 < x < 1.30 and .50 < y < .71):
            raise RuntimeError(f'物块超出侧方抓取范围（前方 {x:.2f} m、左向 {y:+.2f} m）。')
        tool = Rotation.from_euler('ZY', [yaw_of(rotation) + math.pi / 2, math.pi / 2])
        reach = tool.apply([0., 0., 1.])
        # PAD_REACH is calibrated to the flat, high-friction inner faces.  A
        # shallower target lets the blue fingertip shells touch first and can
        # look like a grasp even though the block is not retained.
        grasp = center - PAD_REACH * reach + np.array([0., 0., .006])
        pregrasp = grasp - .065 * reach
        height = self.height
        self.pass_and_pick(pregrasp, grasp, tool, height)
        self.picked = True
        if return_home is not None:
            self.begin_rolling_stow(height)
        holding = self.stow_after_moving_pick(height)
        if return_home is not None:
            self.return_with_block(return_home, holding)

    def wait_for(self, condition, timeout, message, **kwargs):
        def guarded():
            if self.approach_error is not None:
                raise self.approach_error
            if self.rolling_error is not None:
                raise self.rolling_error
            return condition()
        return super().wait_for(guarded, timeout, message, **kwargs)

    def on_return_handoff(self, message):
        if self.return_handoff_pending:
            self.return_handoff_state = message.data
            if message.data == 'active':
                self.end_rolling_stow()
            elif message.data in ('blocked', 'timeout'):
                self.rolling_error = RuntimeError(f'返程滚动交接失败：{message.data}。')
                self.end_rolling_stow()
                self.send_base_speed()

    def begin_rolling_stow(self, rest_height):
        """不插入停车阶段，平缓换向并在后续规划/执行等待中持续倒车。"""
        self.base_start = None
        self.rolling_anchor = self.poses[BASE]
        self.rolling_started = self.rolling_last = self.get_clock().now().nanoseconds / 1e9
        self.rolling_speed = float(self.base_forward_speed)
        self.rolling_distance = 0.
        self.rolling_speeds = []

        def tick():
            try:
                now = self.get_clock().now().nanoseconds / 1e9
                if (not self.base_feedback_ready() or self.fresh_grasp() is None
                        or not self.fresh_sim_feedback(self.joint_sim_time, self.joint_time)):
                    raise RuntimeError('边退边收臂时底盘、物块或关节反馈过期。')
                if self.height < rest_height + LIFT_MINIMUM:
                    raise RuntimeError('边退边收臂时物块离台高度不足。')
                offset, turn = relative(self.rolling_anchor, self.poses[BASE])
                self.rolling_distance = max(self.rolling_distance, -float(offset[0]))
                if self.rolling_distance > STOW_REVERSE_LIMIT or abs(offset[1]) > .020 or turn.magnitude() > .015:
                    raise RuntimeError('收臂期间倒车超出已检查的直线走廊。')
                if self.rolling_guard is not None:
                    self.rolling_guard()
                dt = float(np.clip(now-self.rolling_last, 0., .10))
                self.rolling_last = now
                self.rolling_speed = max(-STOW_REVERSE_SPEED, self.rolling_speed-.07*dt)
                angular = float(np.clip(-1.2*yaw_of(turn), -.06, .06))
                self.send_base_speed(self.rolling_speed, angular)
                if now-self.rolling_started > 1.5:
                    self.rolling_speeds.append(abs(self.base_forward_speed))
            except RuntimeError as exc:
                self.rolling_error = exc
                self.send_base_speed()
                self.rolling_timer.cancel()

        self.rolling_timer = self.create_timer(.05, tick)
        self.get_logger().info('绿块已夹稳，底盘平缓换向，以 3 cm/s 倒出工位并同时收臂。')

    def end_rolling_stow(self):
        if self.rolling_timer is not None:
            self.rolling_timer.cancel()
            self.destroy_timer(self.rolling_timer)
            self.rolling_timer = None
        self.rolling_guard = None

    def stop(self):
        self.end_approach_motion()
        self.approach_error = None
        self.end_rolling_stow()
        self.rolling_error = None
        super().stop()

    def move_carton_relative(self, target, description, holding):
        """轨迹与到位检查均以移动底盘为参考，避免追赶过时的世界坐标。"""
        holding()
        try:
            self.move_straight(compose(self.poses[BASE], target), description, simulated=True, guard=holding)
        except ArmPlanUnavailable as exc:
            self.get_logger().info(f'{exc} 尝试 MoveIt 关节空间避障规划。')
            self.require_valid_carry_state()
            self.move_to_tool_pose(compose(self.poses[BASE], target), description, guard=holding)
        stable_since = None

        def ready():
            nonlocal stable_since
            holding()
            current = relative(self.poses[BASE], self.poses[FLANGE])
            delta, turn = relative(target, current)
            now = self.get_clock().now().nanoseconds/1e9
            if np.linalg.norm(delta) > .006 or turn.magnitude() > .07:
                stable_since = None
                return False
            stable_since = now if stable_since is None else stable_since
            return now-stable_since >= .20

        self.wait_for(ready, 4., f'{description}未在底盘坐标系中到位。', simulated=True)

    def return_with_block(self, home, holding):
        self.wait_for(self.navigator.server_is_ready, 15., '返程 Nav2 未就绪。')
        goal = self.nav_action.Goal(pose=PoseStamped(pose=pose_message(home)))
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.behavior_tree = str(Path(__file__).with_name('room_return.xml').resolve())
        self.get_logger().info('收臂已完成，接入 Nav2 避障返程，持续检查绿块夹持。')
        try:
            holding()
            self.active_goal = self.begin_goal(self.navigator, goal, '连续倒车返程')
            future = self.active_goal.get_result_async()
            self.return_handoff_pending = True
            self.return_handoff_state = None
            response = self.wait_future(self.nav_handoff.call_async(SetBool.Request(data=True)),
                                        3., '返程滚动交接服务超时。')
            if not response.success:
                raise RuntimeError(f'返程滚动交接被拒绝：{response.message}')
            self.wait_for(lambda: self.return_handoff_state == 'active', 3., '返程控制器未接管底盘。')
            self.return_handoff_pending = False
            self.get_logger().info('返程控制已接管，保持倒车方向连续通过，无需原地掉头。')
            alignment_since = None
            align_locally = False
            def finished():
                nonlocal alignment_since, align_locally
                holding()
                if future.done():
                    return True
                now = self.get_clock().now().nanoseconds/1e9
                if (self.base_feedback_ready() and home_alignment_ready(
                        home,compose(self.map_from_odom(),self.poses[BASE]),self.base_motion)):
                    alignment_since = now if alignment_since is None else alignment_since
                    if now-alignment_since >= .5:
                        align_locally = True
                        return True
                else:
                    alignment_since = None
                return False
            self.wait_for(finished, 180., '连续倒车返程超时。', simulated=True)
            if align_locally:
                self.get_logger().info('已低速抵达起点附近，交给原有精停控制完成最终位置与朝向验收。')
            else:
                result = future.result()
                self.active_goal = None
                if result.status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError(f'携物返程失败（导航状态 {result.status}）。')
        finally:
            self.return_handoff_pending = False
            self.end_rolling_stow()
            failure, self.rolling_error = self.rolling_error, None
            try:
                self.set_nav_drive(False)
                self.send_base_speed()
                self.cancel_active_navigation()
            finally:
                self.rolling_error = failure
        self.confirm_return_pose(home, holding)
        holding()
        self.get_logger().info('已携带绿块返回任务起点，移动抓取与返程完成。')

    def stow_after_moving_pick(self, rest_height):
        """动态抓取完成后保持夹紧，把绿块收到底盘中央上方。"""
        rolling = self.rolling_timer is not None
        self.wait_for(lambda: self.base_feedback_ready() and self.base_motion is not None
                      and (rolling or (self.base_motion[0] < .006 and self.base_motion[1] < .025))
                      and self.fresh_grasp() is not None and self.sim_stand is not None,
                      3., '收臂前缺少底盘、绿块或箱体有效反馈。', simulated=True)
        settled = deque()

        def grip_settled():
            sample = self.fresh_grasp()
            if sample is None or self.height < rest_height + LIFT_MINIMUM:
                settled.clear()
                return False
            stamp, held, _ = sample
            settled.append((stamp, held))
            while len(settled) > 1 and stamp-settled[1][0] >= .35:
                settled.popleft()
            shift, turn = relative(settled[0][1], held)
            if np.linalg.norm(shift) > .002 or turn.magnitude() > .035:
                settled.clear()
                return False
            return stamp-settled[0][0] >= .30

        self.wait_for(grip_settled, 2., '收臂前夹持仍在滑动或转动，保持夹紧并停车。', simulated=True)
        _, held, block_on_base = self.sim_grasp
        self.base_start = None if rolling else self.poses[BASE]
        inverse_grip = relative(held, (np.zeros(3), Rotation.identity()))

        # 告诉 MoveIt 绿块已经随夹爪运动，规划收臂时同时检查物块与机器人碰撞。
        dimensions, stand_pose = (reverse_stand_envelope(self.sim_stand, STOW_REVERSE_LIMIT)
                                  if rolling else ([.56, .56, .53], self.sim_stand))
        stand = collision_box('room_search_stand', dimensions, stand_pose)
        attached = collision_box(self.item, [.080, .046, .090], held, FLANGE)
        self.apply_scene(objects=[stand], attached=[AttachedCollisionObject(
            link_name=FLANGE, object=attached,
            touch_links=[*FINGERTIPS, *GRIP_FINGERS, *GRIP_PADS])])
        self.carton_attached = True

        def holding():
            """收臂期间用真实相对位姿和离台高度确认绿块仍被夹住。"""
            sample = self.fresh_grasp()
            if sample is None:
                raise RuntimeError('收臂时绿块位姿反馈中断。')
            current = sample[1]
            shift, turn = relative(held, current)
            if (np.linalg.norm(shift) > .025 or turn.magnitude() > .30
                    or self.height < rest_height + .025):
                raise RuntimeError(
                    f'收臂时绿块夹持不稳：相对滑动 {np.linalg.norm(shift)*1000:.1f} mm，'
                    f'转动 {math.degrees(turn.magnitude()):.1f}°，'
                    f'离台 {(self.height-rest_height)*1000:.1f} mm。')

        self.rolling_guard = holding if rolling else None
        tip, tool = self.poses[FLANGE]
        withdrawn = tip + tool.apply([0., 0., -.09]), tool
        base = self.poses[BASE]
        item_position, item_rotation = compose(base, block_on_base)
        center = compose(base, (np.array([.38, 0., 0.]), Rotation.identity()))[0]
        center[2] = max(item_position[2], rest_height + .050)
        stowed = compose((center, item_rotation), inverse_grip)
        targets = [(relative(base, target), description) for target, description in (
            (withdrawn, '夹持绿块退出箱体侧面'), (stowed, '将绿块收到底盘运输位'))]

        self.get_logger().info('动态抓取完成，保持夹紧并将机械臂收回底盘上方。')
        for target, description in targets:
            self.move_carton_relative(target, description, holding)
        holding()
        self.get_logger().info('机械臂已收回，绿块稳定保持在底盘上方。')
        if rolling:
            speeds = self.rolling_speeds or [abs(self.base_forward_speed)]
            self.get_logger().info(f'边倒车边收臂通过，已倒出 {self.rolling_distance*100:.1f} cm，'
                                   f'换向后实测速度 {min(speeds)*100:.1f}–'
                                   f'{max(speeds)*100:.1f} cm/s。')
        return holding

    def plan_deployment(self, position, orientation):
        """用 MoveIt 规划从当前姿态到车道侧方预抓取位的关节轨迹。"""
        try:
            angles = self.solve_pose((position, orientation))
        except RuntimeError:
            angles = self.solve_pose((position, orientation), APPROACH_SEED)
        goal = MoveGroup.Goal()
        goal.request.group_name = GROUP
        goal.request.start_state.is_diff = True
        goal.request.allowed_planning_time = 4.
        goal.request.max_velocity_scaling_factor = .68
        goal.request.max_acceleration_scaling_factor = .55
        goal.request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=angle, tolerance_above=.003,
                            tolerance_below=.003, weight=1.)
            for name, angle in zip(ARM_JOINTS, angles)])]
        goal.planning_options.plan_only = True
        response = self.send_goal(self.move_group, goal, '规划行驶中展开机械臂')
        trajectory = response.result.planned_trajectory.joint_trajectory
        if response.status != GoalStatus.STATUS_SUCCEEDED or not trajectory.points:
            raise RuntimeError('未找到机械臂展开轨迹。')
        return trajectory

    def prepare_deployment(self, trajectory, rolling_time):
        """将轨迹拆成“入车道前预摆”和“行驶中完成”两段。"""
        times = [stamp_seconds(point.time_from_start) for point in trajectory.points]
        cut_time = times[-1] - rolling_time
        if cut_time <= 0.:
            return trajectory
        first = bisect_right(times, cut_time) - 1
        next_point = first + 1
        if first < 0 or next_point >= len(times):
            raise RuntimeError('无法分段准备机械臂轨迹。')
        for point in trajectory.points:
            point.velocities = []
            point.accelerations = []
        before = np.asarray(trajectory.points[first].positions)
        after = np.asarray(trajectory.points[next_point].positions)
        fraction = (cut_time-times[first]) / (times[next_point]-times[first])
        angles = (before + fraction * (after-before)).tolist()
        cut = JointTrajectoryPoint(positions=angles, time_from_start=Duration(seconds=cut_time).to_msg())
        prefix_points = trajectory.points[:first+1]
        if cut_time > times[first] + .000001:
            prefix_points.append(cut)
        prefix = JointTrajectory(joint_names=trajectory.joint_names, points=prefix_points)
        self.get_logger().info('车道入口预摆机械臂，展开的最后一段随底盘前进完成。')
        response = self.send_goal(self.arm, FollowJointTrajectory.Goal(trajectory=prefix),
                                  '车道入口预摆', timeout=cut_time+6., simulated=True)
        if (response.status != GoalStatus.STATUS_SUCCEEDED
                or response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
            raise RuntimeError('机械臂预摆未完成。')
        trajectory.points = [JointTrajectoryPoint(positions=angles), *trajectory.points[next_point:]]
        for point, t in zip(trajectory.points[1:], times[next_point:]):
            point.time_from_start = Duration(seconds=t-cut_time).to_msg()
        return trajectory

    def corrected_joints(self, names, nominal, offset):
        """用数值雅可比把末端 XYZ 微调量转换为小关节修正。"""
        chain = self.perception.flange
        position, rotation = chain.pose(dict(zip(names, nominal)))
        jacobian = np.empty((6, len(names)))
        step = 1e-4
        for index in range(len(names)):
            perturbed = nominal.copy()
            perturbed[index] += step
            p, r = chain.pose(dict(zip(names, perturbed)))
            jacobian[:3, index] = (p - position) / step
            jacobian[3:, index] = (r * rotation.inv()).as_rotvec() * (.25 / step)
        desired = np.r_[self.poses[BASE][1].inv().apply(offset), np.zeros(3)]
        correction = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .018**2 * np.eye(6), desired)
        return nominal + np.clip(correction, -.075, .075)

    def world_servo_joints(self, names, nominal, desired, lookahead, forward):
        """预测底盘位移后，将世界坐标目标闭环转换为末端关节目标。"""
        # 补偿真实关节控制器的跟踪滞后，而不只求一个正确的静态 IK 目标。
        desired = (desired + np.clip(.8 * (desired-self.poses[FLANGE][0]), -.015, .015)
                   + getattr(self, 'servo_integral', np.zeros(3)))
        predicted_base = (self.poses[BASE][0] + forward *
                          max(0., self.base_forward_speed) * lookahead,
                          self.poses[BASE][1])
        commanded = nominal.copy()
        for _ in range(3):
            local = self.perception.flange.pose(dict(zip(names, commanded)))
            error = desired - compose(predicted_base, local)[0]
            if np.linalg.norm(error) < .002:
                break
            commanded = self.corrected_joints(names, commanded, error)
        return commanded

    def pass_and_pick(self, pregrasp, grasp, tool, height):
        """
        同步执行底盘直行、机械臂补偿、RGB-D 伺服、闭爪和抬升。

        pregrasp/grasp 是里程计坐标系中的末端位置，tool 是末端朝向，
        height 是物体初始高度，仅用于最终的离面验收。
        roll() 是高频闭环，每轮同时更新车速和机械臂短时域指令。
        """
        start = self.poses[BASE] if self.rolling_entry else self.base_start
        reference_center = grasp + PAD_REACH * tool.apply([0., 0., 1.]) - np.array([0., 0., .006])
        forward = start[1].apply([1., 0., 0.])
        deployment_distance = float(np.dot(grasp - start[0], forward)) - .42
        deployment = self.plan_deployment(pregrasp - deployment_distance * forward, tool)
        if not self.rolling_entry:
            deployment = self.prepare_deployment(deployment, deployment_distance / PASS_SPEED)
        planned_time = stamp_seconds(deployment.points[-1].time_from_start)
        deploy_time = max(planned_time + (3. if self.rolling_entry else 0.), deployment_distance / PASS_SPEED)
        speed = deployment_distance / deploy_time
        for point in deployment.points:
            time_from_start = stamp_seconds(point.time_from_start) * deploy_time / planned_time
            point.time_from_start = Duration(seconds=time_from_start).to_msg()
        aligned_time = deploy_time + .75
        approach_time = aligned_time + 1.55
        # Oblique entry views can move the live RGB-D target by about 20 mm.
        # Keep following it for long enough to close without asking the chassis
        # to pause; the extra window is consumed as additional forward travel.
        # 底盘保持前进时，动作窗口不能无限延长：每增加 1 s，机械臂
        # 就要再向后补偿约 55 mm。保持在已验证的可达范围内，收紧闭爪精度
        # 而不是靠延长时间解决偏差。
        lift_time = approach_time + 5.50
        # Lift gently while the chassis continues at full pass speed.  The
        # small block can slide in the pads when the vertical stroke is abrupt.
        # 保持约 15mm/s 的缓慢抬升，但为 35mm 最低验收线留出余量。
        # 运输交接需先稳定达到 50mm，避免刚越过门限就冻结姿态后回落。
        duration = lift_time + LIFT_TARGET / .015
        lift = np.array([0., 0., LIFT_TARGET])

        # 所有时刻都从底盘起步计时；轨迹中预先减去 speed*t*forward，
        # 才能在底盘前进时让末端的世界坐标保持在绿块附近。
        phase_times = (deploy_time, aligned_time, approach_time, lift_time, duration)
        # Settle at the block's longitudinal position before inserting the open fingers.
        targets = [p - speed * t * forward for p, t in
                   zip((pregrasp, grasp, grasp, grasp + lift), phase_times[1:])]
        # Plan from the predicted arm state at the end of the deployment, without moving yet.
        req = GetCartesianPath.Request(group_name=GROUP, link_name=FLANGE, avoid_collisions=True,
                                      max_step=.004, revolute_jump_threshold=.35)
        req.header.frame_id = BASE
        req.start_state = RobotState(is_diff=True, joint_state=JointState(
            name=deployment.joint_names, position=deployment.points[-1].positions))
        req.waypoints = [pose_message(relative(start, (p, tool))) for p in targets]
        result = self.wait_future(self.cartesian_client.call_async(req), 7., '移动补偿规划超时。')
        trajectory = result.solution.joint_trajectory
        # Cartesian 服务会把最后的抬升段也计入 fraction。只要总轨迹超过 85%，
        # 就交给下面的关键点检查：预抓取、插入和闭爪点必须全部真实经过。
        # 因此 86–93% 只可能省略最后一小段抬升，不会放过不完整的抓取路径；
        # 物块是否真正高于箱面 35 mm 仍由后面的仿真位姿验收。
        if result.error_code.val != MoveItErrorCodes.SUCCESS or result.fraction < .85 or not trajectory.points:
            raise RuntimeError(f'侧方补偿轨迹只规划到 {result.fraction:.0%}。')
        points = trajectory.points
        poses = np.array([self.perception.flange.pose(dict(zip(trajectory.joint_names, p.positions)))[0]
                          for p in points])
        boundaries = [0]
        for target in targets[:-1]:
            local, _ = relative(start, (target, tool))
            index = int(np.argmin(np.linalg.norm(poses - local, axis=1)))
            if np.linalg.norm(poses[index] - local) > .008:
                raise RuntimeError('补偿轨迹没有经过夹取关键点。')
            boundaries.append(index)
        boundaries.append(len(points) - 1)
        for i, (first, last) in enumerate(zip(boundaries, boundaries[1:])):
            if first >= last:
                raise RuntimeError('补偿轨迹的阶段顺序无效。')
            for index in range(first, last + 1):
                point = points[index]
                t = phase_times[i] + (phase_times[i + 1] - phase_times[i]) * (index-first)/(last-first)
                point.time_from_start = Duration(seconds=t).to_msg()
        order = [trajectory.joint_names.index(name) for name in deployment.joint_names]
        for point in points[1:]:
            point.positions = [point.positions[i] for i in order]
        deployment.points.extend(points[1:])
        for point in deployment.points:
            point.velocities = []
            point.accelerations = []
        trajectory = deployment
        self.wait_for(lambda: self.arm_topic.get_subscription_count() > 0, 3., '机械臂轨迹控制器未连接。')
        if self.rolling_entry:
            advanced = float(np.dot(self.poses[BASE][0]-start[0], forward))
            shift = max(0., advanced)/speed
            if deploy_time-shift < planned_time:
                raise RuntimeError('连续进场准备耗时过长，已停止以保留机械臂展开时间。')
            for point in trajectory.points:
                point.time_from_start = Duration(seconds=rebased_phase_time(
                    stamp_seconds(point.time_from_start), deploy_time, shift)).to_msg()
            deploy_time -= shift
            aligned_time -= shift
            approach_time -= shift
            lift_time -= shift
            duration -= shift
            start = self.poses[BASE]
            self.get_logger().info(f'轨迹准备中底盘继续前进 {advanced*100:.1f} cm，已重新锚定展开起点。')
        self.end_approach_motion()
        start_time = self.get_clock().now() + Duration(seconds=0. if self.rolling_entry else .25)
        self.base_start = None
        close_request = None
        closing_since = math.inf
        contact_since = None
        moving_contact = False
        traveled = 0.
        lift_at = None
        min_speed = math.inf
        max_speed = 0.
        closing_error = None
        # 抓起后继续前进约 20 cm 即可证明是真正的移动抓取。
        # 原来额外拖行 68 cm 只会放大夹持滑落概率，不增加任务价值。
        pass_distance = float(np.dot(grasp - start[0], forward)) + .30

        times = np.array([stamp_seconds(point.time_from_start) for point in trajectory.points])
        positions = np.array([point.positions for point in trajectory.points]).T
        correction_xyz = np.zeros(3)
        self.servo_integral = np.zeros(3)
        visual_offsets = deque(maxlen=5)
        processed_at = -math.inf
        observed_at = -math.inf
        sent_at = -math.inf
        servo_frames = 0
        drift_since = None
        final_command = None
        carry_offset = None
        carry_joints = None
        airborne_since = None
        capture_since = None
        visual_hold_announced = False
        static_lock_announced = False
        peak_object_height = height
        wrist_samples = deque()
        # 底盘和机械臂共用一个可伸缩的动作时间轴。机械臂暂时落后时，
        # 同时放慢车速和轨迹进度，而不是保持时间轴前进后直接报错。
        phase_elapsed = 0.
        phase_scale = 1.
        last_phase_at = None
        recovery_announced = False
        diagnostic_at = -math.inf

        def roll():
            """移动抓取的单次控制周期；返回 True 表示已夹住并通过终点。"""
            nonlocal close_request, closing_since, contact_since, moving_contact, traveled
            nonlocal lift_at, min_speed, max_speed, closing_error
            nonlocal processed_at, observed_at, sent_at, correction_xyz, servo_frames, drift_since, final_command
            nonlocal carry_offset, carry_joints, airborne_since, capture_since, visual_hold_announced, static_lock_announced
            nonlocal peak_object_height
            nonlocal phase_elapsed, phase_scale, last_phase_at, recovery_announced
            nonlocal diagnostic_at
            raw_elapsed = (self.get_clock().now() - start_time).nanoseconds / 1e9
            if raw_elapsed < 0:
                return False
            now = self.get_clock().now().nanoseconds / 1e9
            if last_phase_at is None:
                last_phase_at = now
            step = float(np.clip(now - last_phase_at, 0., .10))
            last_phase_at = now
            self.measured_base()
            traveled = float(np.dot(self.poses[BASE][0] - start[0], forward))
            # 以实测路程推进轨迹，而不是假定底盘已经走完 speed*t。
            # 底盘加速、降速与图像处理延迟都不能让机械臂跑到另一阶段。
            phase_elapsed = max(phase_elapsed, traveled / speed)
            elapsed = phase_elapsed
            if elapsed >= .75:
                min_speed = min(min_speed, self.base_forward_speed)
                max_speed = max(max_speed, self.base_forward_speed)
                if min_speed < .008:
                    raise RuntimeError('连续通过过程中底盘速度过低。')
            if elapsed >= deploy_time - .35 and not moving_contact:
                wrist_observation = self.wrist_feedback.observation
                using_wrist = (wrist_observation is not None
                               and 0. <= now-wrist_observation[0] < .30)
                observation = wrist_observation if using_wrist else self.block_feedback.observation
                if observation is not None and observation[0] > processed_at and 0. <= now-observation[0] < .30:
                    processed_at, measured = observation
                    offset = measured - reference_center
                    # 相机由斜视变为正侧视时，绿块顶面的可见轮廓会改变。
                    # 如果机械臂直接追逐每帧轮廓中心，会被 3–4 cm 的假漂移带走。
                    # 感知器的可用门限是 65 mm，这里不再用更小的门限把帧全部丢掉。
                    # 先用短窗中值抑制跳变，再将真正发给机械臂的修正限制在 22 mm。
                    if np.linalg.norm(offset) <= (.18 if using_wrist else .065):
                        if servo_frames == 0:
                            self.get_logger().info(
                                f'收到腕部 RGB-D 反馈，首帧偏移 {(1000*offset).round(1).tolist()} mm。')
                        observed_at = processed_at
                        if using_wrist or servo_frames < VISUAL_SERVO_LOCK_FRAMES:
                            visual_offsets.append(offset)
                            filtered = np.median(np.asarray(visual_offsets), axis=0)
                            magnitude = np.linalg.norm(filtered)
                            if not using_wrist and magnitude > .022:
                                filtered *= .022 / magnitude
                            # 帧数很少时不用慢速 EMA，否则在相机被遮挡前只能
                            # 施加一小部分真实修正。中值窗已负责抑制单帧噪声。
                            # 单帧只是候选值，不得覆盖起步前已确认的位置。
                            # 至少两帧后才正式提交动态修正。
                            if servo_frames + 1 >= MIN_SERVO_FRAMES:
                                correction_xyz = filtered
                        servo_frames += 1
            visual_age = now - observed_at
            if (not visual_hold_announced and servo_frames >= MIN_SERVO_FRAMES
                    and .45 < visual_age < VISUAL_LOCK_HOLD):
                visual_hold_announced = True
                self.get_logger().info('夹爪已遮挡腕部相机，保持多帧视觉锁定并用里程计继续补偿。')
            travel_error = speed * elapsed - traveled
            wrist = self.poses[FLANGE][0]
            aim = grasp + correction_xyz
            if not moving_contact and aligned_time <= elapsed < lift_time:
                self.servo_integral = longitudinal_integral(
                    self.servo_integral, aim-wrist, forward, step)
            if now - sent_at >= .065:
                horizon = (.035, .13, .24)
                command_points = []
                if elapsed < duration or carry_offset is None:
                    tracking = float(np.clip(travel_error, -.035, .035))
                    carry_offset = correction_xyz + forward * tracking
                offset = carry_offset.copy()
                if aligned_time <= elapsed < duration:
                    insertion = np.clip((elapsed - aligned_time) / (approach_time - aligned_time), 0., 1.)
                    rise = np.clip((elapsed - lift_time) / (duration - lift_time), 0., 1.)
                    desired = aim + (1. - insertion) * (pregrasp - grasp) + rise * lift
                    offset += np.clip(.55 * (desired - wrist), -.024, .024)
                for lookahead in horizon:
                    future_phase = elapsed + lookahead * max(0., self.base_forward_speed) / speed
                    nominal = np.array([np.interp(future_phase, times, row) for row in positions])
                    if carry_joints is not None:
                        final_command = carry_joints.copy()
                    elif aligned_time <= future_phase:
                        insertion = float(np.clip((future_phase-aligned_time) /
                                                  (approach_time-aligned_time), 0., 1.))
                        rise = float(np.clip((future_phase-lift_time) / (duration-lift_time), 0., 1.))
                        desired = aim + (1-insertion) * (pregrasp-grasp) + rise * lift
                        # 直接对齐预测的真实底盘位姿，不再把世界误差截断到 24mm。
                        final_command = self.world_servo_joints(
                            trajectory.joint_names, nominal, desired, lookahead, forward)
                    else:
                        final_command = self.corrected_joints(trajectory.joint_names, nominal, offset)
                    command_points.append(JointTrajectoryPoint(
                        positions=final_command.tolist(), time_from_start=Duration(seconds=lookahead).to_msg()))
                self.arm_topic.publish(JointTrajectory(joint_names=trajectory.joint_names, points=command_points))
                sent_at = now
            tool_error = wrist - aim
            along_track = float(np.dot(tool_error, forward))
            lateral_vertical_error = np.linalg.norm(tool_error - along_track * forward)
            wrist_samples.append((now, wrist.copy()))
            while len(wrist_samples) > 1 and now - wrist_samples[1][0] >= .18:
                wrist_samples.popleft()
            tracking_target = insertion_target(aim, pregrasp-grasp, elapsed, aligned_time, approach_time)
            tracking_drift = np.linalg.norm(wrist-tracking_target)
            if not moving_contact and aligned_time <= elapsed < lift_time:
                if tracking_drift > .045:
                    next_scale = .40
                # 使用 25/18 mm 的进入/退出滞环，避免误差恰好在 25 mm
                # 附近时车速和日志在两个状态间频繁切换。
                elif tracking_drift > (.018 if recovery_announced else .025):
                    next_scale = .70
                else:
                    next_scale = 1.
            else:
                next_scale = 1.
            if next_scale < 1. and not recovery_announced:
                recovery_announced = True
                self.get_logger().warn(
                    f'机械臂暂时落后 {tracking_drift*1000:.0f} mm，'
                    f'底盘保持前进并同步降速追赶。')
            elif next_scale == 1. and recovery_announced:
                recovery_announced = False
                self.get_logger().info('机械臂已追回目标，恢复正常通过速度。')
            phase_scale = next_scale
            nominal_speed = speed * phase_scale
            command = float(np.clip(nominal_speed + 2. * travel_error,
                                    max(.018, nominal_speed - .012), nominal_speed + .012))
            # 夹爪速度由关节控制器限制，因此在插入轨迹结束前 0.10 s
            # 就开始判断闭爪条件。仍必须通过后面 12 mm 的精度门限。
            if approach_time - .10 <= elapsed < lift_time:
                drift = np.linalg.norm(tool_error)
                # 闭爪前，物块仍是世界中的静止目标，超差说明跟踪失败。
                # 双指夹住后，物块会被夹爪的接触力带动几厘米；此时再用
                # 原桌面坐标检查末端会产生假“补偿超差”。因此该保护只在闭爪前生效。
                # 偏差不再触发立即退出：上面的可伸缩时间轴会同步降低车速
                # 和轨迹进度，给机械臂追回的机会。最终是否对齐仍由下面的
                # 精度门限和 lift_time 前的双指接触共同验收。
                first_stamp, first_wrist = wrist_samples[0]
                # 底盘持续运动时，要求 0.18 s 内小于 4 mm 会过度延迟闭爪。
                # 0.10 s / 6 mm 足以排除剧烈摆动，又不会错过物块从两指间通过的时机。
                wrist_settled = (now - first_stamp >= .10
                                 and np.linalg.norm(wrist - first_wrist) < .006)
                # 内侧夹垫需要覆盖物块的有效接触区域。这组误差界既保证
                # 两个夹垫都落在物块上，又容许相邻 RGB-D 帧之间的小幅漂移。
                aligned = abs(along_track) < .004 and lateral_vertical_error < .008
                if not moving_contact and now - diagnostic_at >= .5:
                    diagnostic_at = now
                    self.get_logger().info(
                        f'移动闭爪检查：纵向 {along_track*1000:+.1f} mm，'
                        f'横向/高度 {lateral_vertical_error*1000:.1f} mm，'
                        f'末端稳定 {wrist_settled}，实测车速 {self.base_forward_speed*100:.1f} cm/s。')
                dynamic_visual_ready = (servo_frames >= MIN_SERVO_FRAMES
                                        and visual_age < VISUAL_LOCK_HOLD)
                static_visual_ready = (servo_frames < MIN_SERVO_FRAMES
                                       and self.prepass_visual_confirmed)
                if (close_request is None and aligned and self.base_forward_speed > .010
                        and wrist_settled and (dynamic_visual_ready or static_visual_ready)):
                    if static_visual_ready and not static_lock_announced:
                        static_lock_announced = True
                        self.get_logger().info(
                            '行驶中视觉被遮挡，使用起步前双帧视觉锁和里程计完成闭爪。')
                    closing_error = (along_track * 1000., lateral_vertical_error * 1000.)
                    goal = GripperCommand.Goal()
                    goal.command.position = MOVING_GRIP_CLOSE
                    goal.command.max_effort = 10.
                    close_request = self.gripper.send_goal_async(goal)
                    closing_since = time.monotonic()
                    self.get_logger().info(f'小车仍在前进，末端对准后闭爪。视觉修正 {1000*np.linalg.norm(correction_xyz):.1f} mm，沿车道误差 {closing_error[0]:+.1f} mm。')
            if close_request is not None and self.grip_goal is None and close_request.done():
                self.grip_goal = close_request.result()
                if not self.grip_goal.accepted:
                    raise RuntimeError('夹爪拒绝闭合。')
                self.grip_result = self.grip_goal.get_result_async()
            if not moving_contact:
                if self.base_forward_speed > .010 and self.touching_both_pads(closing_since):
                    contact_since = now if contact_since is None else contact_since
                    if now - contact_since >= .10:
                        moving_contact = True
                        self.get_logger().info('已确认左右内侧夹垫持续接触，保持夹紧。')
                else:
                    contact_since = None
            # 双指确认接触后不再用“最后一条接触消息的年龄”中止轨迹。
            # Gazebo 在接触点沿夹垫滑动时会间歇性停止上报，这不等于物块已掉落。
            # 后面的 airborne 与 height 检查会用实际离台高度判断是否真正抓稳。
            # 夹爪从接受 action 到两侧建立接触通常需要 0.5 s。
            # 不能在发出闭爪后几百毫秒就宣告失败。
            closing_age = time.monotonic() - closing_since
            if (elapsed >= lift_time and not moving_contact
                    and (close_request is None or closing_age >= 1.0)):
                detail = f'未在有效视觉反馈下闭爪（采用 {servo_frames} 帧）' if closing_error is None else f'已发出闭爪，闭爪时误差 {closing_error}'
                raise RuntimeError(f'抬升前未确认双指接触。{detail}。')
            peak_object_height = max(peak_object_height, self.height)
            sample = self.fresh_grasp()
            # 抛起的绿块也可能超过离台高度，必须同时仍位于两夹垫之间。
            near_pads = (sample is not None
                         and np.linalg.norm(sample[1][0] - [0., 0., PAD_REACH]) < .045)
            airborne = moving_contact and near_pads and self.height > height + LIFT_MINIMUM
            if airborne and self.height >= height + LIFT_CAPTURE and self.base_forward_speed > .010:
                capture_since = now if capture_since is None else capture_since
            else:
                capture_since = None
            if airborne and self.base_forward_speed > .010:
                airborne_since = now if airborne_since is None else airborne_since
                if lift_at is None and capture_since is not None and now-capture_since >= .25:
                    lift_at = traveled
                    # 用已经达到验收高度的实测姿态交接，不能冻结 0.24s
                    # 前视窗口中的未来目标，否则会在交接时产生位置跳变。
                    if not self.fresh_sim_feedback(self.joint_sim_time, self.joint_time):
                        raise RuntimeError('运输交接时关节反馈过期，已停车。')
                    measured = dict(zip(self.joint_state.name, self.joint_state.position))
                    carry_joints = np.array([measured[name] for name in trajectory.joint_names])
                    self.get_logger().info('小车仍在前进，绿块已持续离开箱面。')
            else:
                airborne_since = None
            if elapsed > duration + 3. and (not airborne or lift_at is None):
                gripper = dict(zip(self.joint_state.name, self.joint_state.position)).get(
                    'arm_0_gripper_right_finger_bottom_joint', math.nan)
                raise RuntimeError(f'未能在前进中稳定抬起绿块。'
                                   f'物块最大抬升 {(peak_object_height-height)*1000:.1f} mm，'
                                   f'当前抬升 {(self.height-height)*1000:.1f} mm，'
                                   f'夹垫中心偏移 {(np.linalg.norm(sample[1][0]-[0,0,PAD_REACH])*1000 if sample is not None else math.inf):.1f} mm，'
                                   f'夹爪关节 {gripper:.3f} rad。')
            if (lift_at is not None and traveled >= max(pass_distance, lift_at + .15) and airborne_since is not None
                    and now - airborne_since >= .25 and final_command is not None):
                actual = dict(zip(self.joint_state.name, self.joint_state.position))
                return max(abs(actual[name]-position)
                           for name, position in zip(trajectory.joint_names, final_command)) < .07
            self.send_base_speed(command)
            return False

        if self.handoff_wall_started is not None:
            stage = '行进中交接后的' if self.rolling_entry else '导航完成到移动抓取'
            detail = '，准备期间底盘持续前进。' if self.rolling_entry else '。'
            self.get_logger().info(
                f'{stage}起步准备耗时 {time.monotonic()-self.handoff_wall_started:.2f} 秒{detail}')
        self.get_logger().info(f'开始连续通过，目标车速 {speed*100:.1f} cm/s，机械臂同步补偿。')
        try:
            self.wait_for_base_motion(roll, pass_distance / speed + 20., '侧方移动抓取超时。')
        except BaseException:
            self.send_base_speed()
            raise
        if self.return_home is None:
            self.send_base_speed()
        self.active_goal = None
        self.get_logger().info(f'侧方抓取通过，抬起后继续前进 {(traveled-lift_at)*100:.1f} cm，'
                               f'闭爪时纵向/横向高度误差 {closing_error[0]:+.1f}/{closing_error[1]:.1f} mm，'
                               f'起步后实测速度 {min_speed*100:.1f}–{max_speed*100:.1f} cm/s，视觉反馈 {servo_frames} 帧。')
