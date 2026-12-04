"""
隔壁房间寻物任务的上层状态机。

完整流程：
1. 等待 AMCL 定位和 Nav2 激活。
2. 先在当前位置识别 ArUco 12；看不到时，按 OBSERVATION_POSES 搜索。
3. 标记给出棕色工位在里程计坐标系的位姿，TF 把它转到地图坐标系。
4. 由工位位姿推导车道入口，Nav2 只负责驶入移动抓取起始位。
5. 创建 MovingGrasp，交给腕部 RGB-D 和机械臂完成边走边抓。
6. 低速倒出工位的同时收臂，再携物导航返回最初记录的地图起点。

坐标系：观察点使用 learning_map，视觉观测初始在 learning_odom，
map_from_odom() 在两者之间转换。
"""
import math
from pathlib import Path
import time

from action_msgs.msg import GoalStatus
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, RobotState, MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
from nav2_msgs.srv import GetCostmap
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from moving_grasp import MovingGrasp
from pick_carton import ARM_JOINTS, BASE, FLANGE, GROUP, pose_message
from mapping_sensors import MAP_FRAME, NAV_READY_QOS, NAV_READY_TOPIC, ODOM_FRAME
from workcell_perception import RGBD_TOPIC, WorkcellPerception, camera_observation_flange, compose, relative, yaw_of


# These are camera observation poses in the floor plan. The target pose is measured at runtime.
OBSERVATION_POSES = (
    ('门外观察点', .86, .37, 0.),
    ('房间入口内侧', 3.05, .12, .18),
    ('房间北侧观察点', 4.65, 1.47, .72),
    ('房间南侧观察点', 4.85, -1.1, .75),
)
TARGET = 'search_target'
BLOCK_OFFSET = np.array([-.230, -.220, .310])
STARTUP_OBSERVATION_POSE = (1.00, 0., 0.)


def lane_corridor_free(costmap, entry, runout):
    """在实时全局代价地图中检查整个车身扫过的直线走廊，包含 2cm 足迹余量。"""
    meta = costmap.metadata
    if meta.resolution <= 0. or len(costmap.data) != meta.size_x*meta.size_y:
        return False
    origin = meta.origin
    map_position = np.array([origin.position.x, origin.position.y, 0.])
    map_rotation = Rotation.from_quat([origin.orientation.x, origin.orientation.y,
                                      origin.orientation.z, origin.orientation.w])
    length = np.linalg.norm(runout[0][:2]-entry[0][:2])
    padding = meta.resolution/math.sqrt(2.)
    corners = np.array([[-.54-padding,-.40-padding,0.],[-.54-padding,.40+padding,0.],
                        [length+.54+padding,-.40-padding,0.],
                        [length+.54+padding,.40+padding,0.]])
    corners = map_rotation.inv().apply(entry[0]+entry[1].apply(corners)-map_position)/meta.resolution
    lower = np.floor(corners[:,:2].min(axis=0)).astype(int)
    upper = np.floor(corners[:,:2].max(axis=0)).astype(int)
    if np.any(lower<0) or upper[0]>=meta.size_x or upper[1]>=meta.size_y:
        return False
    x,y = np.meshgrid(np.arange(lower[0],upper[0]+1),np.arange(lower[1],upper[1]+1))
    cells = np.c_[(x.ravel()+.5)*meta.resolution,(y.ravel()+.5)*meta.resolution,np.zeros(x.size)]
    local = entry[1].inv().apply(map_position+map_rotation.apply(cells)-entry[0])
    inside = ((local[:,0]>=-.54-padding)&(local[:,0]<=length+.54+padding)
              &(np.abs(local[:,1])<=.40+padding))
    values = np.asarray(costmap.data,dtype=np.uint8).reshape(meta.size_y,meta.size_x)[y.ravel(),x.ravel()]
    return not np.any(values[inside]>=254)


def lane_merge_poses(entry, yaw):
    """从门中央平滑侧移入车道，两端切线同向，避免在门后硬拐角。"""
    rotation = Rotation.from_euler('z',yaw)
    poses = []
    for u in np.linspace(0.,1.,81):
        blend = u**3*(10.-15.*u+6.*u*u)
        derivative = 30.*u*u*(1.-u)**2
        position = entry+rotation.apply([-.90+.90*u,.60*(1.-blend),0.])
        heading = yaw+math.atan2(-.60*derivative,.90)
        poses.append((position,Rotation.from_euler('z',heading)))
    return poses


class RoomSearch(Node):
    """记录返程起点并负责搜索、导航与移动抓取交接。"""
    def __init__(self):
        super().__init__('husky_room_search', parameter_overrides=[Parameter('use_sim_time', value=True)])
        scene = Path(__file__).resolve().parent / 'worlds' / 'husky_search.sdf'
        self.vision = WorkcellPerception(scene, 'arm_0_end_effector_link')
        self.ready = None
        self.still = False
        self.last_odom = 0.
        self.goal = None
        self.arm_goal = None
        self.joint_state = None
        self.camera_yaw = None
        self.initial_odom_pose = None
        self.home_map_pose = None
        self.coordinator = None
        self.arm_move = ActionClient(self, MoveGroup, '/a200_0000/move_action')
        self.arm_ik = self.create_client(GetPositionIK, '/a200_0000/compute_ik')
        self.navigator = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.lane_navigator = ActionClient(self, FollowPath, '/follow_path')
        self.lane_planner = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')
        self.lane_costmap = self.create_client(GetCostmap, '/global_costmap/get_costmap')
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(Bool, NAV_READY_TOPIC, self.on_ready, NAV_READY_QOS)
        self.create_subscription(Odometry, '/a200_0000/platform/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, '/a200_0000/platform/joint_states',
                                 self.on_joints, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, f'{RGBD_TOPIC}/camera_info', self.vision.on_info,
                                 qos_profile_sensor_data)
        latest_image = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for depth, suffix in ((False, 'image'), (True, 'depth_image')):
            self.create_subscription(Image, f'{RGBD_TOPIC}/{suffix}',
                                     lambda msg, depth=depth: self.vision.on_image(msg, depth=depth, localize=False),
                                     latest_image)
        # 生命周期内统一使用一个执行器，避免 action 客户端在多个 wait set 之间迁移。
        self.coordinator = SingleThreadedExecutor()
        self.coordinator.add_node(self)

    def on_ready(self, message):
        """记录 mapping_sensors 发布的 Nav2 就绪状态。"""
        self.ready = message.data

    def on_joints(self, message):
        self.vision.on_joints(message)
        if set(ARM_JOINTS) <= set(message.name):
            self.joint_state = message

    def aim_camera(self, yaw=0.):
        """同一台腕部相机先抬起朝前寻物，到工位后再转向侧方复测。"""
        if not self.wait_for(lambda: self.joint_state is not None
                             and self.arm_ik.service_is_ready()
                             and self.arm_move.server_is_ready(), 15.):
            raise RuntimeError('腕部相机观察姿态需要机械臂反馈和 MoveIt 就绪。')
        fast_turn = bool(yaw) and self.camera_yaw is not None
        if fast_turn:
            # 观察姿态保持不变，只绕竖直基座关节转动相机，省去抬高和重新求解整臂。
            angles = dict(zip(self.joint_state.name, self.joint_state.position))
            angles[ARM_JOINTS[0]] += math.remainder(yaw-self.camera_yaw, 2*math.pi)
        else:
            desired_flange = camera_observation_flange(
                Path(__file__).parent/'clearpath/room_grasp_camera.urdf.xacro', yaw, .75 if yaw else .72)
            request = GetPositionIK.Request()
            ik = request.ik_request
            ik.group_name, ik.ik_link_name = GROUP, FLANGE
            ik.avoid_collisions = True
            ik.robot_state = RobotState(joint_state=self.joint_state)
            ik.pose_stamped.header.frame_id = BASE
            ik.pose_stamped.pose = pose_message(desired_flange)
            ik.timeout.sec = 3
            future = self.arm_ik.call_async(request)
            if not self.wait_for(future.done, 8.):
                raise RuntimeError('腕部相机观察姿态求解超时。')
            result = future.result()
            if result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'腕部相机观察姿态不可达或碰撞：{result.error_code.val}。')
            angles = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
        goal = MoveGroup.Goal()
        goal.request.group_name = GROUP
        goal.request.start_state.is_diff = True
        goal.request.allowed_planning_time = 5.
        goal.request.max_velocity_scaling_factor = .60 if fast_turn else .4
        goal.request.max_acceleration_scaling_factor = .50 if fast_turn else .3
        goal.request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=angles[name], tolerance_above=.003,
                            tolerance_below=.003, weight=1.) for name in ARM_JOINTS])]
        sent = self.arm_move.send_goal_async(goal)
        if not self.wait_for(sent.done, 10.) or not sent.result().accepted:
            raise RuntimeError('MoveIt 未接受相机观察姿态。')
        self.arm_goal = sent.result()
        done = self.arm_goal.get_result_async()
        if not self.wait_for(done.done, 60.):
            self.stop()
            raise RuntimeError('机械臂摆到相机观察姿态超时。')
        self.arm_goal = None
        if (done.result().status != GoalStatus.STATUS_SUCCEEDED
                or done.result().result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError('机械臂未能安全完成相机观察姿态。')
        self.camera_yaw = yaw
        self.get_logger().info('单台腕部相机已摆到观察姿态。')

    def on_odom(self, message):
        """将里程计送入视觉缓存，并判断底盘是否已经停稳。"""
        self.vision.on_odom(message)
        if self.initial_odom_pose is None:
            position, rotation = self.vision.odometry[-1][1]
            self.initial_odom_pose = position.copy(), rotation
        velocity = message.twist.twist
        self.still = math.hypot(velocity.linear.x, velocity.linear.y) < .02 and abs(velocity.angular.z) < .04
        self.last_odom = time.monotonic()

    def wait_for(self, condition, wall_timeout):
        """在等待条件时持续处理 ROS 回调，避免传感器数据断流。"""
        deadline = time.monotonic() + wall_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if condition():
                return True
            if self.coordinator is None:
                rclpy.spin_once(self, timeout_sec=.10)
            else:
                self.coordinator.spin_once(timeout_sec=.05)
        return False

    def navigation_pose(self, x, y, yaw):
        """构造 learning_map 中的 Nav2 目标位姿。"""
        pose = PoseStamped()
        pose.header.frame_id = MAP_FRAME
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return pose

    def visit(self, name, x, y, yaw):
        self.get_logger().info(f'前往{name} ({x:.2f}, {y:.2f}) m。')
        return self.navigate(self.navigator, NavigateToPose.Goal(pose=self.navigation_pose(x, y, yaw)), name)

    def navigate(self, navigator, goal, name, *, near_goal=None, near_goal_distance=1., rolling_takeover=None,
                 on_started=None):
        """发送单点或多点导航目标，返回是否真正到达。"""
        remaining = math.inf
        def feedback(message):
            nonlocal remaining
            data = message.feedback
            remaining = data.distance_remaining if hasattr(data,'distance_remaining') else data.distance_to_goal
        request = navigator.send_goal_async(goal, feedback_callback=feedback)
        if not self.wait_for(request.done, 10.):
            raise RuntimeError('Nav2 未回应导航请求。')
        handle = request.result()
        if not handle.accepted:
            return False
        self.goal = handle
        result = handle.get_result_async()
        if on_started is not None:
            # 导航控制器已在独立节点执行；等待机械臂时仍处理两者的反馈。
            on_started()
        prepared = False
        captured = False
        def finished():
            nonlocal prepared, captured
            if near_goal is not None and not prepared and not result.done() and 0. < remaining < near_goal_distance:
                prepared = True
                near_goal()
            if prepared and rolling_takeover is not None and not result.done() and rolling_takeover():
                # 安全层已把控制权交给进场控制，取消导航产生的零速不会再转发到底盘。
                cancel = handle.cancel_goal_async()
                if not self.wait_for(cancel.done, 3.) or not self.wait_for(result.done, 5.):
                    raise RuntimeError('连续进场时旧导航目标未能正常取消。')
                captured = True
                return True
            return result.done()
        if not self.wait_for(finished, 180.):
            self.stop()
            raise RuntimeError(f'前往{name}超时。')
        self.goal = None
        return captured or result.result().status == GoalStatus.STATUS_SUCCEEDED

    def observe(self, timeout_sim=5.0):
        """底盘停稳后收集多帧 RGB-D，只返回通过一致性检查的工位位姿。"""
        if not self.wait_for(lambda: self.still and time.monotonic() - self.last_odom < .8, 8.):
            raise RuntimeError('小车尚未停稳或里程计反馈中断。')
        since = self.get_clock().now().nanoseconds / 1e9
        target = None

        def ready():
            nonlocal target
            target = self.vision.stable_fixture_poses(since).get(TARGET)
            return target is not None or self.get_clock().now().nanoseconds / 1e9 - since >= timeout_sim

        if not self.wait_for(ready, 15.):
            raise RuntimeError('观察期间仿真时钟停止更新。')
        return target

    def map_from_odom(self):
        """读取 AMCL 维护的 map<-odom 变换。"""
        try:
            transform = self.tf.lookup_transform(MAP_FRAME, ODOM_FRAME, Time()).transform
        except TransformException as exc:
            raise RuntimeError('已识别目标，但此时地图坐标变换不可用。') from exc
        p, q = transform.translation, transform.rotation
        return np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])

    def direct_lane_goal(self, entry, runout, yaw):
        """只规划一次到车道入口的避障路径，再接入已通过全车身碰撞检查的直线段。"""
        if not self.wait_for(lambda:self.lane_planner.server_is_ready() and self.lane_costmap.service_is_ready(),10.):
            raise RuntimeError('远距离路径规划或全局代价地图服务未就绪。')
        merge = lane_merge_poses(entry,yaw)
        request = self.lane_planner.send_goal_async(ComputePathToPose.Goal(
            goal=self.navigation_pose(*merge[0][0][:2],yaw),planner_id='GridBased'))
        if not self.wait_for(request.done,6.) or not request.result().accepted:
            raise RuntimeError('全局规划器未接受车道入口。')
        self.goal = request.result()
        result = self.goal.get_result_async()
        if not self.wait_for(result.done,15.) or result.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError('无法规划到抓取车道入口的避障路径。')
        self.goal = None
        path = result.result().result.path
        if not path.poses:
            raise RuntimeError('远距离规划返回空路径。')
        future = self.lane_costmap.call_async(GetCostmap.Request())
        if not self.wait_for(future.done,6.):
            raise RuntimeError('全局地图未及时返回，无法检查进场走廊。')
        rotation = Rotation.from_euler('z',yaw)
        if (not lane_corridor_free(future.result().map,(entry,rotation),(runout,rotation))
                or not all(lane_corridor_free(future.result().map,point,point) for point in merge)):
            raise RuntimeError('完整车身的直线进场走廊被障碍物或未知区域占用。')
        path.poses.extend(self.navigation_pose(*point[:2],yaw_of(turn)) for point,turn in merge)
        count = max(1,math.ceil(np.linalg.norm(runout[:2]-entry[:2])/.04))
        path.poses.extend(self.navigation_pose(*(entry+(runout-entry)*i/count)[:2],yaw)
                          for i in range(count+1))
        self.get_logger().info(f'远距离避障路径和直线抓取段已一次规划完成，共 {len(path.poses)} 个路径点。')
        return FollowPath.Goal(path=path,controller_id='LaneApproach',goal_checker_id='general_goal_checker')

    def report(self, target):
        """报告目标，计算车道入口，导航到交接点后启动移动抓取。"""
        map_from_odom = self.map_from_odom()
        position, heading = station_in_map = compose(map_from_odom, target)
        local, _ = relative(self.vision.base(), target)
        self.get_logger().info(f'找到绿块工位（ArUco 12）。地图坐标 '
                               f'({position[0]:.2f}, {position[1]:.2f}) m，'
                               f'相对底盘前方 {local[0]:.2f} m、左向 {local[1]:+.2f} m。')

        # 大标记定位整个棕色工位。BLOCK_OFFSET 是绿块座位相对工位的几何偏移，
        # 它用来生成粗抓取目标；最终几毫米修正仍由腕部深度相机完成。
        approach = position + heading.apply(BLOCK_OFFSET + [-.93, -.60, 0.])
        # 门后须留出车尾与旋转余量，再进入持续直线段；引导点不作为停车目标。
        entry = approach - heading.apply([.45, 0., 0.])
        runout = approach + heading.apply([.70, 0., 0.])
        yaw = yaw_of(heading)
        self.get_logger().info(f'远距离路线直接接入抓取车道，直线引导段从 '
                               f'({entry[0]:.2f}, {entry[1]:.2f}) m 开始，不再设置停车停靠点。')
        grasp = MovingGrasp()
        grasp.block_feedback.max_offset = .23
        capture_target = None
        entry_report_at = -math.inf
        coordinator = self.coordinator
        coordinator.add_node(grasp)
        grasp.control_executor = coordinator

        def take_over():
            nonlocal capture_target, entry_report_at
            station = relative(self.map_from_odom(), station_in_map)
            now = self.get_clock().now().nanoseconds/1e9
            fresh_station = self.vision.stable_fixture_poses(now-.8).get(TARGET)
            if fresh_station is not None:
                delta,turn = relative(station,fresh_station)
                if np.all(np.abs(delta)<[.22,.12,.08]) and turn.magnitude()<.12:
                    station = fresh_station
            block = compose(station, (BLOCK_OFFSET, Rotation.identity()))
            grasp.block_feedback.reference = block[0]
            local, _ = relative(self.vision.base(), block)
            remaining = -relative(block,self.vision.base())[0][0]
            if remaining < .84:
                raise RuntimeError('驶入交接区后车道姿态或腕部视觉未通过验收，已取消进场。')
            if remaining < 1.6 and time.monotonic()-entry_report_at > .6:
                entry_report_at = time.monotonic()
                angle = math.degrees(abs(math.remainder(yaw_of(grasp.poses['base_link'][1])-yaw_of(block[1]),2*math.pi))) if 'base_link' in grasp.poses else math.inf
                self.get_logger().info(f'连续进场验收：沿车道余量 {remaining:.2f} m，侧向 {local[1]:.2f} m，'
                                       f'朝向误差 {angle:.1f}°，视觉 {grasp.confirmed_block()}'
                                       f'（{getattr(grasp.block_feedback,"diagnostic","等待处理")}）。')
            if not grasp.entry_ready(block):
                return False
            grasp.handoff_wall_started = time.monotonic()
            request = grasp.nav_takeover.call_async(SetBool.Request(data=True))
            if not self.wait_for(request.done, 3.) or not request.result().success:
                raise RuntimeError('安全层未允许导航到抓取的连续交接。')
            grasp.begin_approach_motion(block)
            capture_target = block
            self.get_logger().info(f'行进中直接交接：物块前方 {local[0]:.2f} m，'
                                   f'侧向 {local[1]:.2f} m，车速 {grasp.base_forward_speed*100:.1f} cm/s。')
            return True

        try:
            initial = compose(target, (BLOCK_OFFSET, Rotation.identity()))
            grasp.block_feedback.reference = initial[0]
            goal = self.direct_lane_goal(entry,runout,yaw)
            if not self.navigate(self.lane_navigator, goal, '连续抓取车道',
                                 near_goal=lambda:self.aim_camera(.55), near_goal_distance=2.0,
                                 rolling_takeover=take_over) or capture_target is None:
                raise RuntimeError('未能完成导航到移动抓取的连续交接。')
            grasp.run(capture_target, return_home=self.home_map_pose)
        finally:
            self.stop()
            grasp.stop()
            coordinator.remove_node(grasp)
            grasp.control_executor = None
            grasp.destroy_node()

    def grasp_at_stand(self, stand, handoff_started=None):
        """把工位位姿转换为绿块粗位姿，并运行独立的移动抓取控制器。"""
        target = compose(stand, (BLOCK_OFFSET, Rotation.identity()))
        grasp = MovingGrasp()
        grasp.control_executor = self.coordinator
        self.coordinator.add_node(grasp)
        grasp.handoff_wall_started = handoff_started
        try:
            grasp.run(target, return_home=self.home_map_pose)
        finally:
            grasp.stop()
            self.coordinator.remove_node(grasp)
            grasp.control_executor = None
            grasp.destroy_node()

    def run(self):
        """就绪后记录起点，搜索工位，交接移动抓取与携物返程。"""
        if not self.wait_for(lambda: self.ready is not None, 125.) or not self.ready:
            raise RuntimeError('AMCL 定位或 Nav2 激活失败。')
        if not self.wait_for(lambda: self.navigator.server_is_ready() and self.lane_navigator.server_is_ready(), 15.):
            raise RuntimeError('Nav2 导航动作未就绪。')
        if not self.wait_for(lambda: self.initial_odom_pose is not None, 8.):
            raise RuntimeError('缺少任务起点里程计，无法记录返程位置。')
        position, rotation = compose(self.map_from_odom(), self.initial_odom_pose)
        self.home_map_pose = (np.array([*position[:2], 0.]), Rotation.from_euler('z', yaw_of(rotation)))
        self.get_logger().info(f'记录任务起点 ({position[0]:.2f}, {position[1]:.2f}) m，抓取后携物返回。')
        startup_goal = NavigateToPose.Goal(pose=self.navigation_pose(*STARTUP_OBSERVATION_POSE))
        def prepare_while_driving():
            self.get_logger().info('开局已开始向观察点前进，同时准备机械臂观察姿态。')
            self.aim_camera()
            self.get_logger().info('开局机械臂准备完成，已与小车前进行程重叠。')
        if not self.navigate(self.navigator,startup_goal,'起步观察点',on_started=prepare_while_driving):
            raise RuntimeError('小车未能到达起步观察点。')
        now = self.get_clock().now().nanoseconds/1e9
        target = self.vision.stable_fixture_poses(now-.8).get(TARGET)
        if target is None:
            target = self.observe()
        if target is not None:
            self.report(target)
            return
        self.get_logger().info('首个前进观察点未看到目标，继续按地图观察点搜索隔壁房间。')
        for name, x, y, yaw in OBSERVATION_POSES:
            if not self.visit(name, x, y, yaw):
                self.get_logger().warning(f'{name}不可达，继续检查下一个观察点。')
                continue
            target = self.observe()
            if target is not None:
                self.report(target)
                return
            self.get_logger().info(f'{name}尚未看到目标。')
        raise RuntimeError('观察点搜索完毕，未识别到目标箱。')

    def stop(self):
        """终止尚未完成的 Nav2 目标，供异常退出和 Ctrl+C 共用。"""
        if rclpy.ok():
            for attribute in ('goal', 'arm_goal'):
                handle = getattr(self, attribute)
                if handle is not None:
                    cancel = handle.cancel_goal_async()
                    self.wait_for(cancel.done, 3.)
                    setattr(self, attribute, None)


def main():
    rclpy.init()
    node = RoomSearch()
    try:
        node.run()
        return 0
    except RuntimeError as exc:
        node.get_logger().error(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.stop()
        node.coordinator.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
