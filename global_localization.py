"""Initialize AMCL from the saved map and verify convergence before navigation."""

from collections import deque
from dataclasses import dataclass
import math
import time

from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.srv import SetInitialPose
import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from std_srvs.srv import Empty

from workcell_perception import stamp_seconds


# Each retry observes from a different position. Turns are signed durations at 0.30 rad/s.
LOCALIZATION_VIEWPOINTS = ((0., 2.2), (3.8, 4.2), (-7.6, 5.0))


def yaw_of_quaternion(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def rotate_points(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]])


@dataclass(frozen=True)
class LocalizationScan:
    stamp: float
    hits: np.ndarray
    free_ends: np.ndarray
    xy: np.ndarray
    yaw: float


def combine_scans(history, reference, laser_xy, window):
    """Express recent observations in the reference scan's base frame."""
    frames = [reference]
    for frame in reversed(history):
        if frame.stamp < reference.stamp - window:
            break
        if frames[-1].stamp - frame.stamp >= .32:
            frames.append(frame)
        if len(frames) == 12:
            break

    hits, origins, ends, beam_origins = [], [], [], []
    for frame in frames:
        offset = rotate_points(frame.xy - reference.xy, -reference.yaw)
        turn = frame.yaw - reference.yaw
        origin = rotate_points(laser_xy, turn) + offset
        hits.append(rotate_points(frame.hits, turn) + offset)
        origins.append(np.broadcast_to(origin, frame.hits.shape))
        beams = frame.free_ends[::max(1, math.ceil(len(frame.free_ends) / 24))] if len(frames) > 1 else frame.free_ends
        ends.append(rotate_points(beams, turn) + offset)
        beam_origins.append(np.broadcast_to(origin, beams.shape))
    hits = np.concatenate(hits)
    # Repeated hits in the same small patch do not add independent evidence.
    cells = np.floor(hits / .035).astype(int)
    _, unique = np.unique(cells, axis=0, return_index=True)
    keep = np.sort(unique)
    return hits[keep], np.concatenate(origins)[keep], np.concatenate(ends), np.concatenate(beam_origins)


def match_scan(grid, resolution, hits, hit_origins, free_ends, free_origins):
    """Find a distinct pose supported by laser hits and unobstructed beam interiors."""
    if len(hits) < 12 or len(free_ends) < 12:
        return None
    if len(hits) > 64:
        subset = np.linspace(0, len(hits) - 1, 64, dtype=int)
        hits, hit_origins = hits[subset], hit_origins[subset]
    if len(free_ends) > 96:
        subset = np.linspace(0, len(free_ends) - 1, 96, dtype=int)
        free_ends, free_origins = free_ends[subset], free_origins[subset]
    occupied = grid >= 65
    clearance = distance_transform_edt(~occupied) * resolution
    rows, cols = np.nonzero((grid == 0) & (clearance >= .38))
    stride = max(1, round(.10 / resolution), math.ceil(math.sqrt(len(rows) / 10000)))
    coarse = (rows % stride == 0) & (cols % stride == 0)
    positions = (np.column_stack((cols[coarse], rows[coarse])) + .5) * resolution
    if not len(positions):
        return None
    inner = np.concatenate([hit_origins + f * (hits - hit_origins) for f in (.45, .75)])
    rays = free_ends - free_origins
    length = np.linalg.norm(rays, axis=1)
    extent = np.clip(length - .22, .0, 6.5)
    fractions = np.linspace(.05, 1.0, 56)[None, :] * (extent / np.maximum(length, .01))[:, None]
    free_probes = free_origins[:, None] + rays[:, None] * fractions[:, :, None]
    height, width = grid.shape

    def sample(cells, offsets, field, outside):
        x, y = np.floor((cells[:, None] + offsets) / resolution).astype(np.int32).transpose(2, 0, 1)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return np.where(valid, field[y.clip(0, height - 1), x.clip(0, width - 1)], outside)

    def score(cells, yaw):
        distances = sample(cells, rotate_points(hits, yaw), clearance, .8)
        crossed = sample(cells, rotate_points(inner, yaw), occupied, True).mean(axis=1)
        matches = (distances <= .18).mean(axis=1)
        likelihood = np.exp(-.5 * (distances / .11)**2).mean(axis=1) - .75 * crossed
        return likelihood, matches

    def free_conflicts(cells, yaw):
        probes = rotate_points(free_probes.reshape(-1, 2), yaw)
        # A saved map's border only limits coverage. It is not a wall.
        crossed = sample(cells, probes, occupied, False)
        return crossed.reshape(len(cells), *fractions.shape).any(axis=2).mean(axis=1)

    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    scores = np.full((len(angles), len(positions)), -math.inf)
    count = min(24, len(positions))
    for row, yaw in zip(scores, angles):
        likelihood, _ = score(positions, yaw)
        shortlist = np.argpartition(likelihood, -count)[-count:]
        row[shortlist] = likelihood[shortlist] - 1.25 * free_conflicts(positions[shortlist], yaw)
    angle_index, point_index = np.unravel_index(scores.argmax(), scores.shape)
    center, heading = positions[point_index], angles[angle_index]
    xy_distance = np.linalg.norm(positions - center, axis=1)
    angle_distance = np.abs((angles - heading + math.pi) % math.tau - math.pi)
    distinct = (xy_distance[None, :] > .40) | (angle_distance[:, None] > .40)
    competing = scores[distinct].max(initial=-math.inf)

    dx, dy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
    fine = center + resolution * np.column_stack((dx.ravel(), dy.ravel()))
    fine = fine[sample(fine, np.zeros((1, 2)), grid == 0, False)[:, 0]
                & (sample(fine, np.zeros((1, 2)), clearance, 0.)[:, 0] >= .38)]
    best = (-math.inf, 0., 1., heading, 0)
    for yaw in heading + np.radians([-5., -2.5, 0., 2.5, 5.]):
        values, matches = score(fine, yaw)
        crossed = free_conflicts(fine, yaw)
        values -= 1.25 * crossed
        i = int(values.argmax())
        if values[i] > best[0]:
            best = values[i], matches[i], crossed[i], yaw, i
    value, overlap, crossed, yaw, index = best
    if value < .52 or overlap < .70 or crossed > .20 or scores.max() - competing < .055:
        return None
    return fine[index], yaw, overlap


class GlobalLocalization:
    def __init__(self, node, map_frame, output, laser_xy):
        self.node, self.map_frame, self.output = node, map_frame, output
        self.laser_xy = np.asarray(laser_xy)
        self.reset = node.create_client(Empty, '/reinitialize_global_localization')
        self.update = node.create_client(Empty, '/request_nomotion_update')
        self.initial_pose = node.create_client(SetInitialPose, '/set_initial_pose')
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_sub = node.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.pose_sub = node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, 10)
        self.map_obstacles = None
        self.scan_seed_attempts = 0
        self.seeded_from_scan = False
        self.viewpoint_started = None
        self.viewpoint_linear = None
        self.last_update_request = -math.inf
        self.last_estimate = '尚未收到可比较的 AMCL 位姿'
        self.scans = deque(maxlen=90)
        self.samples = deque(maxlen=4)
        self.last_pose_stamp = -math.inf
        self.wall_start = None
        self.seed_stamp = None
        self.pending = None
        self.moving = False
        self.confirmed = False
        self.timed_out = False

    def record_scan(self, stamp, hits, endpoints, odom_pose):
        if self.scans and stamp <= self.scans[-1].stamp:
            return
        xy = np.array([odom_pose.position.x, odom_pose.position.y])
        self.scans.append(LocalizationScan(stamp, hits, endpoints, xy, yaw_of_quaternion(odom_pose.orientation)))

    def on_map(self, message):
        if message.header.frame_id != self.map_frame:
            return
        info = message.info
        grid = np.asarray(message.data).reshape(info.height, info.width)
        rows, cols = np.nonzero(grid >= 65)
        if not len(rows) or not np.any(grid == 0):
            return
        origin = info.origin
        self.map_grid, self.map_resolution = grid, info.resolution
        self.map_yaw = yaw_of_quaternion(origin.orientation)
        self.map_origin = np.array([origin.position.x, origin.position.y])
        occupied = (np.column_stack((cols, rows)) + .5) * info.resolution
        self.map_obstacles = cKDTree(rotate_points(occupied, self.map_yaw) + self.map_origin)

    def on_pose(self, message):
        stamp = stamp_seconds(message.header.stamp)
        if (self.seed_stamp is None or stamp <= max(self.seed_stamp, self.last_pose_stamp)
                or message.header.frame_id != self.map_frame or not self.scans or self.confirmed):
            return
        self.last_pose_stamp = stamp
        covariance = [message.pose.covariance[i] for i in (0, 7, 35)]
        reference = min(self.scans, key=lambda scan: abs(scan.stamp - stamp))
        scan_gap = abs(reference.stamp - stamp)
        points = reference.hits
        if scan_gap <= .08 and len(points) < 12:
            points, _, _, _ = combine_scans(self.scans, reference, self.laser_xy, window=1.8)
        limits = (.16**2, .16**2, .23**2)
        if scan_gap > .08 or len(points) < 12:
            self.last_estimate = f'有效雷达点 {len(points)} 个，最近帧时间差 {scan_gap:.2f} 秒'
            self.samples.clear()
            return

        pose = message.pose.pose
        xy = np.array([pose.position.x, pose.position.y])
        yaw = yaw_of_quaternion(pose.orientation)
        if not np.all(np.isfinite([*xy, yaw])):
            self.samples.clear()
            return
        distances, _ = self.map_obstacles.query(rotate_points(points, yaw) + xy, distance_upper_bound=.18)
        overlap = np.mean(np.isfinite(distances))
        self.last_estimate = (f'雷达匹配 {overlap:.0%}，'
                              f'AMCL 方差 x/y/航向 {covariance[0]:.3f}/{covariance[1]:.3f}/{covariance[2]:.3f}')
        if overlap < .70 or not all(0 <= value <= limit for value, limit in zip(covariance, limits)):
            self.samples.clear()
            return
        if self.samples:
            last_stamp, last_xy, last_yaw = self.samples[-1]
            gap = stamp - last_stamp
            if (gap > 1.2 or math.dist(xy, last_xy) > .12
                    or abs(math.remainder(yaw - last_yaw, math.tau)) > .14 + .28 * gap):
                self.samples.clear()
            elif gap < .16:
                return
        self.samples.append((stamp, xy, yaw))
        self.confirmed = len(self.samples) == 4

    def stop(self):
        if self.moving:
            self.output.publish(Twist())
            self.moving = False

    def seed_from_scan(self, now):
        self.scan_seed_attempts += 1
        self.viewpoint_started = None
        latest = self.scans[-1]
        window = 0. if self.scan_seed_attempts == 1 and len(latest.hits) >= 12 else 6.0
        evidence = combine_scans(self.scans, latest, self.laser_xy, window)
        match = match_scan(self.map_grid, self.map_resolution, *evidence)
        logger = self.node.get_logger()
        if match is None:
            logger.info(f'全地图匹配使用 {len(evidence[0])} 个不同落点，未找到唯一位姿，继续等待 AMCL。')
            return
        local_xy, local_yaw, overlap = match
        x, y = rotate_points(local_xy, self.map_yaw) + self.map_origin
        yaw = local_yaw + self.map_yaw
        request = SetInitialPose.Request()
        request.pose.header.frame_id = self.map_frame
        request.pose.header.stamp = self.node.get_clock().now().to_msg()
        pose = request.pose.pose.pose
        pose.position.x, pose.position.y = float(x), float(y)
        pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        for index, variance in ((0, .10**2), (7, .10**2), (35, .12**2)):
            request.pose.pose.covariance[index] = variance
        self.samples.clear()
        self.seeded_from_scan = True
        self.seed_stamp = now
        self.pending = self.initial_pose.call_async(request)
        logger.info(f'全地图雷达匹配得到候选 ({x:.2f}, {y:.2f}) m，匹配 {overlap:.0%}，交给 AMCL 验证。')

    def observe_from_new_viewpoint(self, now, stopped, can_move):
        index = self.scan_seed_attempts - 2
        turn_seconds, drive_seconds = LOCALIZATION_VIEWPOINTS[index]
        if self.viewpoint_started is None:
            self.viewpoint_started = now
            self.viewpoint_linear = None
            self.node.get_logger().info(f'定位候选尚未收敛，开始第 {index + 1} 次换位观察。')

        phase = now - self.viewpoint_started
        linear = angular = 0.
        if phase < abs(turn_seconds):
            angular = math.copysign(.30, turn_seconds)
        elif phase < abs(turn_seconds) + drive_seconds:
            if self.viewpoint_linear is None:
                speed = .08 if index == 0 else .10
                self.viewpoint_linear = next((value for value in (speed, -speed) if can_move(value, 0.)), 0.)
            linear = self.viewpoint_linear
        if (linear or angular) and can_move(linear, angular):
            command = Twist()
            command.linear.x, command.angular.z = linear, angular
            self.output.publish(command)
            self.moving = True
            return

        self.stop()
        if (phase >= abs(turn_seconds) + drive_seconds and stopped and self.scans
                and self.initial_pose.service_is_ready()):
            self.seed_from_scan(now)

    def step(self, now, sensors_ready, linear_speed, angular_speed, can_move):
        logger = self.node.get_logger()
        if self.timed_out:
            return False
        wall_now = time.monotonic()
        if self.wall_start is None:
            self.wall_start = wall_now
        if not self.confirmed and wall_now - self.wall_start > 90.0:
            self.stop()
            self.timed_out = True
            logger.error(f'AMCL 全局重定位超时，底盘已停车。最后一次检查：{self.last_estimate}。')
            return False
        if not sensors_ready:
            self.stop()
            return False
        if self.confirmed:
            self.stop()
            return linear_speed < .02 and angular_speed < .04
        if self.pending is not None:
            if not self.pending.done():
                self.stop()
                return False
            self.pending = None
        if self.seed_stamp is None:
            if (self.map_obstacles is not None and self.reset.service_is_ready()
                    and self.update.service_is_ready()):
                self.pending = self.reset.call_async(Empty.Request())
                self.seed_stamp = now
                logger.info('AMCL 已开始全局重定位，使用雷达扫描搜索地图中的初始位姿。')
            return False

        elapsed = now - self.seed_stamp
        match_due = ((self.scan_seed_attempts == 0 and 2.0 <= elapsed < 2.5)
                     or (self.scan_seed_attempts < 2 and elapsed >= 32.0))
        stopped = linear_speed < .02 and angular_speed < .04
        if (not self.seeded_from_scan and match_due and stopped
                and self.scans and self.initial_pose.service_is_ready()):
            self.seed_from_scan(now)
            return False
        if not self.seeded_from_scan and 2.5 <= elapsed < 32.0:
            angular = next((speed for speed in (.25, -.25) if can_move(0., speed)), 0.0)
            if angular:
                command = Twist()
                command.angular.z = angular
                self.output.publish(command)
                self.moving = True
                return False
            logger.warning('全局定位时转动区域受阻，正在停车匹配雷达。', throttle_duration_sec=5.)
        if self.seeded_from_scan and elapsed >= 9.0:
            self.seeded_from_scan = False
            self.scan_seed_attempts = max(2, self.scan_seed_attempts)
        if not self.seeded_from_scan and 2 <= self.scan_seed_attempts < 2 + len(LOCALIZATION_VIEWPOINTS):
            self.observe_from_new_viewpoint(now, stopped, can_move)
            return False
        self.stop()
        if now - self.last_update_request >= .55 and self.update.service_is_ready():
            self.last_update_request = now
            self.pending = self.update.call_async(Empty.Request())
        return False
