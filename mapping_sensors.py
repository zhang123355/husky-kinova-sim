"""传感器整理、定位启动和 Nav2 安全转发节点。

主要职责：
- 建立 learning_map -> learning_odom -> learning_base -> 传感器 的独立 TF 树。
- 清除 2D 雷达中打在自身车体上的回波，发给 SLAM/AMCL/Nav2。
- 把 RGB-D 深度图反投影为 PointCloud2，供 RViz 学习和调试。
- 导航模式下启动 map_server 和 AMCL，可选执行全局自定位。
- 在 Nav2 cmd_vel 与真实底盘之间做速度限幅、雷达预测防撞和超时停车。

本节点不规划路线。全局/局部路线由 Nav2 计算，这里只审核最终速度。
"""

from pathlib import Path
from collections import deque
import math
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, Twist
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan, PointCloud2, PointField
from std_msgs.msg import Bool, Header, String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

from base_navigation import DOCK_CLEARANCE
from workcell_perception import RGBD_TOPIC, SCAN_TOPIC, JointChain, WristCameraPoses, simulation_robot, stamp_seconds


MAP_FRAME = 'learning_map'
ODOM_FRAME = 'learning_odom'
BASE_FRAME = 'learning_base'
LASER_FRAME = 'learning_laser'
CAMERA_FRAME = 'learning_camera_optical'
SCAN_OUT = '/husky_mapping/scan'
CLOUD_OUT = '/husky_mapping/depth_points'
NAV_CMD = '/husky_navigation/cmd_vel'
NAV_DRIVE_SERVICE = '/husky_navigation/enable_drive'
NAV_HANDOFF_SERVICE = '/husky_navigation/rolling_handoff'
NAV_HANDOFF_TOPIC = '/husky_navigation/handoff_state'
NAV_TAKEOVER_SERVICE = '/husky_navigation/nearfield_takeover'
NAV_READY_TOPIC = '/husky_navigation/ready'
NAV_READY_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
BASE_CMD = '/a200_0000/cmd_vel'


def depth_points(depth, intrinsic, *, stride=4, near=.15, far=6.0):
    """Back-project optical-Z depth to optical-frame XYZ in metres."""
    sample = depth[::stride, ::stride]
    valid = np.isfinite(sample) & (sample > near) & (sample < far)
    rows, cols = np.nonzero(valid)
    z = sample[rows, cols]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    return np.column_stack(((cols * stride - cx) * z / fx, (rows * stride - cy) * z / fy, z)).astype('<f4')


def cloud_message(points, stamp):
    """将 N×3 float32 数组封装为 ROS PointCloud2。"""
    fields = [PointField(name=axis, offset=4 * index, datatype=PointField.FLOAT32, count=1)
              for index, axis in enumerate('xyz')]
    return PointCloud2(header=Header(stamp=stamp, frame_id=CAMERA_FRAME), height=1, width=len(points),
                       fields=fields, is_bigendian=False, is_dense=True, point_step=12,
                       row_step=12 * len(points), data=points.tobytes())


def clean_scan(message, laser):
    """把原始雷达转到车体坐标，删除落在 Husky 自身轮廓中的点。"""
    ranges = np.asarray(message.ranges, dtype=float)
    angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
    no_hit = np.isposinf(ranges) | (ranges >= message.range_max)
    hits = np.isfinite(ranges) & (ranges >= message.range_min) & ~no_hit
    r = ranges[hits]
    rays = np.c_[r * np.cos(angles[hits]), r * np.sin(angles[hits]), np.zeros(len(r))]
    points = laser[0] + laser[1].apply(rays)
    occluded = np.all(np.abs(points[:, :2]) <= DOCK_CLEARANCE, axis=1)
    # Ignore self returns; report no-hit beams as free rays beyond the mapping range.
    ranges[no_hit] = message.range_max - .01
    ranges[~(no_hit | hits)] = np.nan
    ranges[np.flatnonzero(hits)[occluded]] = np.nan
    return ranges.tolist()


def mount_transform(frame, pose):
    """生成 learning_base 到某传感器的静态 TF。"""
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = BASE_FRAME, frame
    transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = map(float, pose[0])
    q = transform.transform.rotation
    q.x, q.y, q.z, q.w = map(float, pose[1].as_quat())
    return transform


def scan_allows_motion(points, linear, angular):
    """用 0.48 s 短时轨迹预测车体矩形是否会扫到雷达障碍。"""
    for dt in (0.0, .16, .32, .48):
        yaw = angular * dt
        c, s = math.cos(yaw), math.sin(yaw)
        if abs(angular) < 1e-6:
            offset = np.array([linear * dt, 0.])
        else:
            offset = linear / angular * np.array([s, 1 - c])
        x, y = (points - offset).T
        if np.any((np.abs(c * x + s * y) <= DOCK_CLEARANCE[0])
                  & (np.abs(-s * x + c * y) <= DOCK_CLEARANCE[1])):
            return False
    return True


class LocalizationStartup:
    """按 lifecycle 顺序激活 map_server 和 AMCL；响应丢失时重新查询状态。"""

    def __init__(self, node):
        self.node = node
        self.nodes = deque((name, node.create_client(GetState, f'/{name}/get_state'),
                            node.create_client(ChangeState, f'/{name}/change_state'))
                           for name in ('husky_map_server', 'amcl'))
        self.pending = None
        self.transition = None
        self.deadline = time.monotonic() + 25.

    def step(self):
        if not self.nodes:
            return True
        now = time.monotonic()
        name, state_client, change_client = self.nodes[0]
        if now >= self.deadline:
            raise RuntimeError(f'{name} 未能在 25 秒内完成地图定位启动。')
        if self.pending is not None:
            client, future, expires = self.pending
            if future.done():
                self.pending = None
                response = future.result() if future.exception() is None else None
                if client is state_client and response is not None:
                    state = response.current_state.id
                    if state == State.PRIMARY_STATE_ACTIVE:
                        self.node.get_logger().info(f'{name} 已激活。')
                        self.nodes.popleft()
                        return not self.nodes
                    self.transition = {State.PRIMARY_STATE_UNCONFIGURED: Transition.TRANSITION_CONFIGURE,
                                       State.PRIMARY_STATE_INACTIVE: Transition.TRANSITION_ACTIVATE}.get(state)
                return False
            if now >= expires:
                client.remove_pending_request(future)
                self.pending = None
                self.node.get_logger().warning(f'{name} 状态切换或查询响应超时，重新查询当前状态。')
            return False

        if self.transition is not None:
            if change_client.service_is_ready():
                request = ChangeState.Request(transition=Transition(id=self.transition))
                self.pending = change_client, change_client.call_async(request), now + 2.
                self.transition = None
        elif state_client.service_is_ready():
            self.pending = state_client, state_client.call_async(GetState.Request()), now + 2.
        return False


class MappingSensors(Node):
    """连接仿真传感器、SLAM/AMCL 和底盘速度接口的中间节点。"""
    def __init__(self):
        super().__init__('husky_mapping_sensors')
        robot = simulation_robot(Path(__file__).resolve().parent / 'clearpath')
        self.laser = JointChain(robot, 'training_lidar').pose({})
        self.camera_poses = WristCameraPoses(robot)
        self.static_tf = StaticTransformBroadcaster(self)
        self.odom_tf = TransformBroadcaster(self)
        self.static_tf.sendTransform([mount_transform(LASER_FRAME, self.laser)])

        self.info = None
        self.guard_navigation = self.declare_parameter('guard_navigation', False).value
        self.navigation_enabled = self.declare_parameter('navigation_enabled', True).value
        auto_localize = self.declare_parameter('auto_localize', False).value
        self.odom_stamp = self.odom_received = -math.inf
        self.bridge = CvBridge()
        self.scan = self.create_publisher(LaserScan, SCAN_OUT, qos_profile_sensor_data)
        self.cloud = self.create_publisher(PointCloud2, CLOUD_OUT, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/a200_0000/platform/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, '/a200_0000/platform/joint_states',
                                 self.on_camera_joints, qos_profile_sensor_data)
        self.create_subscription(LaserScan, SCAN_TOPIC, self.on_scan, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, RGBD_TOPIC + '/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, RGBD_TOPIC + '/depth_image', self.on_depth, qos_profile_sensor_data)
        if self.guard_navigation:
            from nav2_msgs.srv import ManageLifecycleNodes

            self.nav_output = self.create_publisher(Twist, BASE_CMD, 10)
            self.nav_ready = self.create_publisher(Bool, NAV_READY_TOPIC, NAV_READY_QOS)
            self.nav_handoff_state = self.create_publisher(String, NAV_HANDOFF_TOPIC, NAV_READY_QOS)
            self.nav_handoff_deadline = None
            self.nav_points = np.empty((0, 2))
            self.scan_stamp = self.scan_received = self.nav_received = -math.inf
            self.nav_moving = False
            self.nav_report_at = None
            self.odom_twist = Twist()
            self.create_subscription(Twist, NAV_CMD, self.on_nav_cmd, 10)
            self.create_service(SetBool, NAV_DRIVE_SERVICE, self.set_navigation_enabled)
            self.create_service(SetBool, NAV_HANDOFF_SERVICE, self.begin_rolling_handoff)
            self.create_service(SetBool, NAV_TAKEOVER_SERVICE, self.release_to_nearfield)
            steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
            self.nav_watchdog = self.create_timer(.1, self.stop_on_stale, clock=steady_clock)
            self.nav_tf = Buffer(node=self)
            self.nav_tf_listener = TransformListener(self.nav_tf, self)
            self.nav_lifecycle = self.create_client(ManageLifecycleNodes, '/lifecycle_manager_navigation/manage_nodes')
            self.nav_start_request = ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.STARTUP)
            self.localization_startup = LocalizationStartup(self)
            self.localizer = None
            self.odom_angular_speed = math.inf
            if auto_localize:
                from global_localization import GlobalLocalization

                self.localizer = GlobalLocalization(self, MAP_FRAME, self.nav_output, self.laser[0][:2])
                self.localization_odom = deque(maxlen=30)
            self.nav_start_timer = self.create_timer(.2 if auto_localize else .5,
                                                     self.start_navigation_when_localized, clock=steady_clock)

    def on_camera_joints(self, message):
        self.camera_poses.on_joints(message)
        pose = self.camera_poses.at(stamp_seconds(message.header.stamp))
        if pose is not None:
            transform = mount_transform(CAMERA_FRAME, pose)
            transform.header.stamp = message.header.stamp
            self.odom_tf.sendTransform(transform)

    def on_odom(self, message):
        """发布 odom->base TF，并为全局定位保留同期里程计。"""
        self.odom_stamp = stamp_seconds(message.header.stamp)
        self.odom_received = time.monotonic()
        self.odom_angular_speed = abs(message.twist.twist.angular.z)
        self.odom_twist = message.twist.twist
        transform = TransformStamped()
        transform.header = Header(stamp=message.header.stamp, frame_id=ODOM_FRAME)
        transform.child_frame_id = BASE_FRAME
        pose = message.pose.pose
        if self.guard_navigation and self.localizer is not None and not self.localizer.confirmed:
            if self.localization_odom and self.odom_stamp < self.localization_odom[-1][0]:
                self.localization_odom.clear()
                self.localizer.scans.clear()
            self.localization_odom.append((self.odom_stamp, pose))
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose.position.z
        transform.transform.rotation = pose.orientation
        self.odom_tf.sendTransform(transform)

    def odom_ready(self):
        age = self.get_clock().now().nanoseconds / 1e9 - self.odom_stamp
        return -.05 <= age < .8 and time.monotonic() - self.odom_received < 2.

    def start_navigation_when_localized(self):
        """定时检查地图、AMCL、里程计和雷达，条件满足后才激活 Nav2。"""
        logger = self.get_logger()
        try:
            if not self.localization_startup.step():
                return
        except RuntimeError as exc:
            self.nav_start_timer.cancel()
            self.nav_output.publish(Twist())
            self.nav_ready.publish(Bool(data=False))
            logger.error(str(exc))
            return
        odom_ok, scan_ok = self.odom_ready(), self.scan_ready()
        if self.localizer is not None:
            now = self.get_clock().now().nanoseconds / 1e9
            localized = self.localizer.step(now, odom_ok and scan_ok, abs(self.odom_twist.linear.x),
                                            self.odom_angular_speed, self.localization_motion_clear)
            if self.localizer.timed_out:
                self.nav_start_timer.cancel()
                self.nav_ready.publish(Bool(data=False))
                return
            if odom_ok and scan_ok and not localized:
                return
        if not odom_ok:
            logger.warning('等待 Husky 里程计 /a200_0000/platform/odom，请确认 Gazebo 中小车已生成且仿真正在运行。',
                           throttle_duration_sec=8.)
            return
        if not scan_ok:
            logger.warning('等待有效的 Gazebo 雷达数据。', throttle_duration_sec=8.)
            return
        if not self.nav_tf.can_transform(MAP_FRAME, BASE_FRAME, rclpy.time.Time()):
            if self.localizer is None:
                logger.info('已收到里程计和雷达，请在导航 RViz 中用 2D Pose Estimate 初始化一次定位。',
                            throttle_duration_sec=8.)
            return
        if not self.nav_lifecycle.service_is_ready():
            return
        self.nav_start_timer.cancel()
        logger.info('AMCL 全局定位稳定，正在激活 Nav2。' if self.localizer is not None
                    else 'AMCL 已建立地图到车身的坐标变换，正在激活 Nav2。')
        self.nav_lifecycle.call_async(self.nav_start_request).add_done_callback(self.on_navigation_started)

    def localization_motion_clear(self, linear, angular):
        """全局定位探索动作的安全检查，防止盲目旋转/平移撞障碍。"""
        if linear:
            if not self.localizer.scans:
                return False
            scan = self.localizer.scans[-1]
            if abs(self.scan_stamp - scan.stamp) > .15:
                return False
            longitudinal, lateral = scan.free_ends.T
            direction = math.copysign(1., linear)
            covered = lateral[(direction * longitudinal > .70)
                              & (np.abs(lateral) < .45 * direction * (longitudinal - self.laser[0][0]))]
            if not (np.any(covered < -.05) and np.any(covered > .05)):
                return False
        return scan_allows_motion(self.nav_points, 2.0 * linear, angular)

    def on_navigation_started(self, future):
        result = future.result()
        ready = result is not None and result.success
        self.nav_ready.publish(Bool(data=ready))
        if ready:
            self.get_logger().info('Nav2 已就绪。')
        else:
            self.get_logger().error('Nav2 激活失败，请查看导航节点的首条错误并重新启动导航任务。')

    def on_scan(self, message):
        """清洗并转发雷达，同时更新防撞点集和全局定位扫描历史。"""
        message.ranges = clean_scan(message, self.laser)
        if self.guard_navigation:
            ranges = np.asarray(message.ranges)
            hits = np.isfinite(ranges) & (ranges < message.range_max - .02)
            angles = message.angle_min + np.flatnonzero(hits) * message.angle_increment
            r = ranges[hits]
            directions = np.c_[r * np.cos(angles), r * np.sin(angles), np.zeros(len(r))]
            self.nav_points = (self.laser[0] + self.laser[1].apply(directions))[:, :2]
            self.scan_stamp = stamp_seconds(message.header.stamp)
            self.scan_received = time.monotonic()
            if self.localizer is not None and not self.localizer.confirmed and self.localization_odom:
                odom_stamp, pose = min(self.localization_odom, key=lambda item: abs(item[0] - self.scan_stamp))
                beam_indices = np.arange(0, len(ranges), 4)
                beam_indices = beam_indices[np.isfinite(ranges[beam_indices])]
                beam_angles = message.angle_min + beam_indices * message.angle_increment
                beam_ranges = ranges[beam_indices]
                beams = np.c_[beam_ranges * np.cos(beam_angles), beam_ranges * np.sin(beam_angles),
                              np.zeros(len(beam_indices))]
                endpoints = (self.laser[0] + self.laser[1].apply(beams))[:, :2]
                if abs(odom_stamp - self.scan_stamp) <= .07:
                    self.localizer.record_scan(self.scan_stamp, self.nav_points[r < 8.0], endpoints, pose)
        message.header.frame_id = LASER_FRAME
        self.scan.publish(message)

    def scan_ready(self):
        age = self.get_clock().now().nanoseconds / 1e9 - self.scan_stamp
        return -.05 <= age < .45 and time.monotonic() - self.scan_received < .75

    def set_navigation_enabled(self, request, response):
        """在 Nav2 近场交接给抓放控制器时，开关导航速度转发。"""
        if self.navigation_enabled and not request.data:
            self.nav_output.publish(Twist())
        self.navigation_enabled = request.data
        self.nav_handoff_deadline = None
        self.nav_moving = False
        self.nav_report_at = time.monotonic() + 3.0 if request.data else None
        self.last_nav_command = Twist()
        self.last_nav_output = Twist()
        self.nav_status = '尚未收到 Nav2 速度'
        response.success = True
        return response

    def begin_rolling_handoff(self, request, response):
        """旧控制器继续低速行驶，首个有效 Nav2 指令到来时才交接；超时停车。"""
        if not request.data:
            return self.set_navigation_enabled(request, response)
        if self.navigation_enabled or not self.odom_ready() or not self.scan_ready():
            response.success = False
            response.message = '滚动交接需要近场控制权与新鲜的里程计、雷达。'
            return response
        self.set_navigation_enabled(request, response)
        self.nav_handoff_deadline = time.monotonic()+2.5
        self.nav_handoff_state.publish(String(data='waiting'))
        return response

    def release_to_nearfield(self, request, response):
        """近场控制已就绪时交出导航控制权，保留当前有效速度而不插入零速。"""
        command = self.last_nav_output
        if (not request.data or not self.navigation_enabled or not self.odom_ready() or not self.scan_ready()
                or time.monotonic()-self.nav_received > .4 or command.linear.x <= .015
                or not scan_allows_motion(self.nav_points, command.linear.x, command.angular.z)):
            response.success = False
            response.message = '进场速度、雷达或里程计不满足连续交接条件。'
            return response
        self.navigation_enabled = False
        self.nav_moving = False
        self.nav_handoff_deadline = None
        self.nav_report_at = None
        response.success = True
        return response

    def on_nav_cmd(self, message):
        """审核 Nav2 速度：检查数值、限幅、检查新鲜传感器和短时防撞后再转发。"""
        if not self.navigation_enabled:
            return
        self.nav_received = time.monotonic()
        self.last_nav_command = message
        output = Twist()
        linear, angular = message.linear.x, message.angular.z
        if (self.nav_handoff_deadline is not None and linear == 0. and angular == 0.
                and time.monotonic() < self.nav_handoff_deadline):
            return
        if not math.isfinite(linear) or not math.isfinite(angular):
            self.nav_status = '速度指令无效'
        elif linear or angular:
            linear = max(-.12, min(.22, linear))
            angular = max(-.55, min(.55, angular))
            if self.odom_ready() and self.scan_ready() and scan_allows_motion(self.nav_points, linear, angular):
                output.linear.x, output.angular.z = linear, angular
                self.nav_status = '已转发'
            else:
                self.nav_status = '雷达防撞或反馈过期'
                self.get_logger().warning('导航停车。里程计或雷达反馈过期，或车身前进区域有障碍。',
                                          throttle_duration_sec=3.)
        else:
            self.nav_status = 'Nav2 指令为零'
        if (self.nav_handoff_deadline is not None and -.020 < output.linear.x < 0.
                and abs(output.angular.z) < .05):
            # 速度平滑器刚从零起步时，近场控制继续稳定倒车，等两侧速度接近再交接。
            return
        self.last_nav_output = output
        if self.nav_handoff_deadline is not None:
            self.nav_handoff_deadline = None
            self.nav_handoff_state.publish(String(
                data='active' if output.linear.x or output.angular.z else 'blocked'))
        self.nav_moving = bool(output.linear.x or output.angular.z)
        self.nav_output.publish(output)

    def stop_on_stale(self):
        """看门狗：导航指令或传感器中断超过阈值时立即发布零速度。"""
        now = time.monotonic()
        if self.nav_handoff_deadline is not None:
            reason = ('blocked' if not self.odom_ready() or not self.scan_ready()
                      else 'timeout' if now >= self.nav_handoff_deadline else None)
            if reason is not None:
                self.nav_handoff_deadline = None
                self.navigation_enabled = False
                self.nav_output.publish(Twist())
                self.nav_handoff_state.publish(String(data=reason))
        if self.nav_moving and (not self.odom_ready() or not self.scan_ready()
                                or now - self.nav_received > .4):
            self.last_nav_output = Twist()
            self.nav_status = '速度或传感器反馈中断，已停车'
            self.nav_output.publish(self.last_nav_output)
            self.nav_moving = False
        if self.nav_report_at is not None and now >= self.nav_report_at:
            command, output, measured = self.last_nav_command, self.last_nav_output, self.odom_twist
            self.get_logger().info(
                f'导航速度 [m/s, rad/s]，指令 ({command.linear.x:+.3f}, {command.angular.z:+.3f})，'
                f'转发 ({output.linear.x:+.3f}, {output.angular.z:+.3f})，'
                f'实测 ({measured.linear.x:+.3f}, {measured.angular.z:+.3f})。{self.nav_status}。')
            self.nav_report_at = now + 5.0

    def on_info(self, message):
        matrix = np.asarray(message.k).reshape((3, 3))
        if np.all(np.isfinite(matrix)) and min(matrix[0, 0], matrix[1, 1]) > 0:
            self.info = (message.height, message.width), matrix

    def on_depth(self, message):
        """校验深度图后转换为实时点云；该点云不参与 2D SLAM。"""
        if self.info is None or (message.height, message.width) != self.info[0]:
            return
        if self.camera_poses.at(stamp_seconds(message.header.stamp)) is None:
            return
        if message.encoding not in ('32FC1', '16UC1'):
            return
        try:
            depth = self.bridge.imgmsg_to_cv2(message, desired_encoding='passthrough')
        except CvBridgeError as exc:
            self.get_logger().warning(f'深度图转换失败：{exc}', throttle_duration_sec=5.)
            return
        if message.encoding == '16UC1':
            depth = depth.astype(np.float32) * .001
        points = depth_points(depth, self.info[1])
        self.cloud.publish(cloud_message(points, message.header.stamp))


def main():
    rclpy.init()
    node = MappingSensors()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
