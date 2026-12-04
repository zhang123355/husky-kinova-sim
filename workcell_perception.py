"""RGB-D + ArUco + 2D 雷达的工位感知层。

固定标记用来识别“这是哪个工位”并估计工位 6D 位姿；
深度数据给出标记/物体的米制距离；2D 雷达负责将周围轮廓聚类为避障矩形。
所有运行时观测都表示在里程计坐标系；SDF 只读取标记尺寸和安装偏移，
不读取模型的世界坐标来“作弊”定位。
"""

from collections import deque
from dataclasses import dataclass
from itertools import groupby
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from base_navigation import DOCK_CLEARANCE


SCAN_TOPIC = '/husky_training/scan'
RGBD_TOPIC = '/husky_training/rgbd'
IDENTITY = Rotation.identity()


def compose(parent, child):
    origin, rotation = parent
    return origin + rotation.apply(child[0]), rotation * child[1]


def relative(parent, target):
    origin, rotation = parent
    inverse = rotation.inv()
    return inverse.apply(target[0] - origin), inverse * target[1]


def transform_pose(value):
    xyz, q = value.position, value.orientation
    return np.array([xyz.x, xyz.y, xyz.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(rotation):
    x, y, _ = rotation.apply([1., 0., 0.])
    return math.atan2(y, x)


def sdf_pose(element):
    values = np.fromstring(element.findtext('pose', '0 0 0 0 0 0'), sep=' ')
    return values[:3], Rotation.from_euler('xyz', values[3:])


@dataclass(frozen=True)
class Marker:
    body: str
    size: float
    pose: tuple
    fixed: bool


def align_rack_pose(rack, bench, tag_offset):
    """Regularize an ambiguous rack heading using the parallel workbench in this workcell."""
    yaw = yaw_of(bench[1])
    if abs(math.remainder(yaw - yaw_of(rack[1]), math.tau)) <= .40:
        return rack
    tag_center = rack[0] + rack[1].apply(tag_offset)
    orientation = Rotation.from_euler('z', yaw)
    return tag_center - orientation.apply(tag_offset), orientation


def read_markers(scene):
    """Read only tag size and mounting offset. The model's world pose is never read here."""
    markers = {}
    for model in ET.parse(scene).findall('world/model'):
        for link in model.findall('link'):
            for visual in link.findall('visual'):
                name = visual.get('name', '').split('_')
                if len(name) != 3 or name[0] != 'tag' or name[2] != 'black':
                    continue
                size = float(visual.findtext('geometry/mesh/scale').split()[0])
                markers[int(name[1])] = Marker(model.get('name'), size,
                                               compose(sdf_pose(link), sdf_pose(visual)),
                                               model.findtext('static') == 'true')
    return markers


class JointChain:
    def __init__(self, robot, end):
        parents = {node.find('child').get('link'): node for node in robot.findall('joint')}
        self.chain = []
        while end != 'base_link':
            joint = parents[end]
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            angles = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
            axis = joint.find('axis')
            vector = None if joint.get('type') == 'fixed' else np.fromstring(axis.get('xyz'), sep=' ')
            self.chain.insert(0, (joint.get('name'), (xyz, Rotation.from_euler('xyz', angles)), vector))
            end = joint.find('parent').get('link')

    def pose(self, joint_angles):
        pose = np.zeros(3), IDENTITY
        for name, offset, axis in self.chain:
            pose = compose(pose, offset)
            if axis is not None:
                pose = pose[0], pose[1] * Rotation.from_rotvec(axis * joint_angles[name])
        return pose


class WristCameraPoses:
    """按图像时间查找相机外参；没有同期关节数据时拒绝使用旧外参。"""
    def __init__(self, robot):
        self.chain = JointChain(robot, 'training_rgbd_optical')
        self.required = {name for name, _, axis in self.chain.chain if axis is not None}
        self.history = deque(maxlen=200)

    def on_joints(self, message):
        angles = dict(zip(message.name, message.position))
        if not self.required <= angles.keys():
            return
        stamp = stamp_seconds(message.header.stamp)
        if self.history and stamp < self.history[-1][0]:
            self.history.clear()
        self.history.append((stamp, self.chain.pose(angles)))

    def at(self, stamp):
        if not self.history:
            return None
        time, pose = min(self.history, key=lambda frame: abs(frame[0]-stamp))
        return pose if abs(time-stamp) <= .08 else None


def simulation_robot(setup):
    import xacro

    model = xacro.process_file(str(setup.resolve() / 'robot.urdf.xacro'), mappings={'is_sim': 'true'})
    return ET.fromstring(model.toxml())


def wrist_camera_mount(calibration):
    """返回末端到成像原点的刚性外参，包含传感器自身的局部偏移。"""
    element = ET.parse(calibration)
    sensor = element.find("gazebo/sensor[@name='room_wrist_rgbd']")
    joint = element.find("joint[@name='room_wrist_camera_mount']/origin")
    mount = (np.fromstring(joint.get('xyz'), sep=' '),
             Rotation.from_euler('xyz', np.fromstring(joint.get('rpy','0 0 0'), sep=' ')))
    return compose(mount, sdf_pose(sensor))


def camera_observation_flange(calibration, yaw=0., height=.65):
    """由观察视线和固定安装外参求末端目标，返回 base_link 中的位姿。"""
    mount = wrist_camera_mount(calibration)
    camera = np.array([.35, .02, height]), Rotation.from_euler('ZY', [yaw, .25])
    return compose(camera, relative(mount, (np.zeros(3), Rotation.identity())))


def camera_look_at_flange(calibration, origin, target):
    """让腕部相机正对实测目标；输入与返回值均在底盘坐标系中。"""
    origin, target = np.asarray(origin, dtype=float), np.asarray(target, dtype=float)
    direction = target - origin
    horizontal = np.linalg.norm(direction[:2])
    if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < .05:
        raise ValueError('相机观察点与目标距离不足或坐标无效。')
    yaw = math.atan2(direction[1], direction[0])
    pitch = math.atan2(-direction[2], horizontal)
    camera = origin, Rotation.from_euler('ZY', [yaw, pitch])
    return compose(camera, relative(wrist_camera_mount(calibration), (np.zeros(3), IDENTITY)))


def depth_marker_pose(pixels, depth, intrinsics, distortion, size, cv2):
    low = np.maximum(np.floor(np.min(pixels, axis=0)).astype(int), 0)
    high = np.minimum(np.ceil(np.max(pixels, axis=0)).astype(int) + 1, depth.shape[::-1])
    x0, y0 = low
    x1, y1 = high
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    roi = depth[y0:y1, x0:x1]
    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(pixels - low).astype(np.int32), 1)
    mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
    row, col = np.nonzero((mask != 0) & np.isfinite(roi) & (roi > .15) & (roi < 8.))
    if len(row) < 8:
        return None
    step = max(1, len(row) // 400)
    samples = np.c_[col[::step] + x0, row[::step] + y0].astype(float)
    z = roi[row[::step], col[::step]]

    def rays(image_points):
        normalized = cv2.undistortPoints(image_points.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
        return np.c_[normalized, np.ones(len(normalized))]

    points = rays(samples) * z[:, None]
    center = np.mean(points, axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    normal = vectors[-1]
    if np.max(np.abs((points - center) @ normal)) > .008:
        return None
    corners = rays(pixels)
    projection = corners @ normal
    if np.any(np.abs(projection) < .07):
        return None
    corners *= ((center @ normal) / projection)[:, None]
    x = (corners[1] + corners[2] - corners[0] - corners[3]) / 2
    y = (corners[0] + corners[1] - corners[2] - corners[3]) / 2
    if not all(.65 * size < np.linalg.norm(edge) < 1.35 * size for edge in (x, y)):
        return None
    x /= np.linalg.norm(x)
    y -= x * np.dot(x, y)
    y /= np.linalg.norm(y)
    facing = np.cross(x, y)
    center = np.mean(corners, axis=0)
    if np.dot(facing, center) >= 0.:
        return None
    return center, Rotation.from_matrix(np.column_stack((x, y, facing)))


def marker_observations(gray, depth, intrinsics, distortion, markers, camera, cv2):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    observations = {}
    if ids is None:
        return observations
    for pixels, marker_id in zip(corners, ids.flatten()):
        marker = markers.get(int(marker_id))
        pixels = pixels.reshape(4, 2)
        quality = abs(cv2.contourArea(pixels))
        if marker is None or quality < 36:
            continue
        edge_pixels = np.min(np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1))
        radius = int(np.clip(edge_pixels / 6, 1, 4))
        boundary = np.asarray(gray.shape[::-1]) - radius - 1
        if np.all(pixels > radius) and np.all(pixels < boundary):
            cv2.cornerSubPix(gray, pixels, (radius, radius), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 15, .03))
        model_from_tag = relative(marker.pose, (np.zeros(3), IDENTITY))
        measured = depth_marker_pose(pixels.astype(float), depth, intrinsics, distortion, marker.size, cv2)
        if measured is not None:
            model = compose(compose(camera, measured), model_from_tag)
            if model[1].apply([0., 0., 1.])[2] > .94:
                if marker.body not in observations or quality > observations[marker.body][1]:
                    observations[marker.body] = (model, quality, marker)
                continue
        center = np.mean(pixels, axis=0)
        col, row = np.rint(center).astype(int)
        patch = depth[max(0, row - 2):row + 3, max(0, col - 2):col + 3]
        good_depth = patch[np.isfinite(patch) & (patch > .15) & (patch < 8.0)]
        if good_depth.size < 5:
            continue
        z = float(np.median(good_depth))
        half = marker.size / 2
        square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
        solved, rvecs, tvecs, errors = cv2.solvePnPGeneric(square, pixels, intrinsics, distortion,
                                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not solved:
            continue
        compare = []
        for rv, tv, error in zip(rvecs, tvecs, errors):
            tv = tv.reshape(3)
            depth_tolerance = max(.035, .08 * z) if marker.fixed else max(.07, .24 * z)
            if not np.all(np.isfinite(rv)) or not np.all(np.isfinite(tv)) or tv[2] <= 0:
                continue
            if abs(tv[2] - z) > depth_tolerance:
                continue
            pos = tv * (z / tv[2])
            rotation = Rotation.from_rotvec(rv.reshape(3))
            if np.dot(rotation.apply([0., 0., 1.]), pos) >= 0.:
                continue
            tag = compose(camera, (pos, rotation))
            model = compose(tag, model_from_tag)
            upright = model[1].apply([0., 0., 1.])[2]
            if upright < (.94 if marker.fixed else .78):
                continue
            compare.append((float(error.item()) + 12 * (1 - upright), model))
        if compare:
            pose = min(compare, key=lambda entry: entry[0])[1]
            if marker.body not in observations or quality > observations[marker.body][1]:
                observations[marker.body] = (pose, quality, marker)
    return observations


class WorkcellPerception:
    """维护里程计、视觉工位/物体历史和局部雷达障碍。"""
    def __init__(self, scene, flange):
        import cv2
        from cv_bridge import CvBridge

        self.cv2 = cv2
        cv2.setNumThreads(1)
        self.bridge = CvBridge()
        self.markers = read_markers(scene)
        robot = simulation_robot(Path(scene).parent.parent / 'clearpath')
        self.flange = JointChain(robot, flange)
        self.camera_poses = WristCameraPoses(robot)
        self.camera = None
        self.laser = JointChain(robot, 'training_lidar').pose({})
        self.odometry = deque(maxlen=150)
        self.correction = np.zeros(3), IDENTITY
        self.fixtures = {}
        self.fixture_observations = {}
        self.objects = {}
        self.object_history = {}
        self.object_observations = {}
        self.seen = {}
        self.rgb = self.depth = self.intrinsics = self.distortion = None
        self.processed_rgb = -math.inf
        self.scan_stamp = -math.inf
        self.scan_grid_stamp = -math.inf
        self.scan = np.empty((0, 3))
        self.scan_cells = {}

    def on_joints(self, message):
        self.camera_poses.on_joints(message)
        if self.camera_poses.history:
            self.camera = self.camera_poses.history[-1][1]

    def on_odom(self, message):
        stamp = stamp_seconds(message.header.stamp)
        if self.odometry and stamp < self.odometry[-1][0]:
            self.odometry.clear()
            self.fixtures.clear()
            self.fixture_observations.clear()
            self.objects.clear()
            self.object_history.clear()
            self.object_observations.clear()
            self.seen.clear()
            self.scan_cells.clear()
            self.correction = np.zeros(3), IDENTITY
            self.processed_rgb = self.scan_stamp = -math.inf
            self.scan_grid_stamp = -math.inf
            self.rgb = self.depth = None
        self.odometry.append((stamp, transform_pose(message.pose.pose)))

    def odom_at(self, stamp):
        if not self.odometry:
            return None
        nearest, pose = min(self.odometry, key=lambda frame: abs(frame[0] - stamp))
        return pose if abs(nearest - stamp) < .15 else None

    def base(self):
        return compose(self.correction, self.odometry[-1][1]) if self.odometry else None

    def on_info(self, message):
        k = np.asarray(message.k).reshape(3, 3)
        if k[0, 0] > 0 and k[1, 1] > 0:
            self.intrinsics, self.distortion = k, np.asarray(message.d)

    def on_image(self, message, *, depth, localize):
        stamp = stamp_seconds(message.header.stamp)
        if depth:
            if message.encoding not in ('32FC1', '16UC1'):
                return
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding='passthrough')
            self.depth = stamp, image.astype(np.float32) * (.001 if message.encoding == '16UC1' else 1.)
        else:
            self.rgb = stamp, self.bridge.imgmsg_to_cv2(message, desired_encoding='mono8')
        if self.rgb is None or self.depth is None or self.intrinsics is None:
            return
        stamp, gray = self.rgb
        depth_stamp, metric = self.depth
        odom = self.odom_at(stamp)
        camera = self.camera_poses.at(stamp)
        if (stamp <= self.processed_rgb or abs(stamp - depth_stamp) > .06
                or odom is None or camera is None or gray.shape != metric.shape):
            return
        self.processed_rgb = stamp
        observations = marker_observations(gray, metric, self.intrinsics, self.distortion,
                                           self.markers, camera, self.cv2)
        self.update_landmarks(observations, odom, stamp, localize)

    def update_landmarks(self, observations, odom, stamp, localize):
        anchors = [(quality, name, pose) for name, (pose, quality, marker) in observations.items()
                   if marker.fixed and name in self.fixtures and quality > 200]
        anchor = None
        if localize and anchors:
            _, anchor, seen = max(anchors, key=lambda item: item[0])
            known_pos, known_rotation = self.fixtures[anchor]
            observed_world = compose(odom, seen)
            angle = yaw_of(known_rotation) - yaw_of(observed_world[1])
            desired = Rotation.from_euler('z', angle)
            old_pos, old_rotation = self.correction
            increment = math.remainder(angle - yaw_of(old_rotation), math.tau)
            rotation = Rotation.from_euler('z', yaw_of(old_rotation) + float(np.clip(.6 * increment, -.09, .09)))
            translation = known_pos - desired.apply(observed_world[0])
            translation[2] = 0.
            shift = np.clip(.6 * (translation - old_pos), -.08, .08)
            self.correction = old_pos + shift, rotation
        camera_base = compose(self.correction, odom)
        bench = self.fixtures.get('workbench')
        for name, (pose, quality, marker) in observations.items():
            world = compose(camera_base, pose)
            if name == 'rack' and bench is not None:
                world = align_rack_pose(world, bench, marker.pose[0])
            if marker.fixed:
                flat_pose = world[0], Rotation.from_euler('z', yaw_of(world[1]))
                history = self.fixture_observations.setdefault(name, deque(maxlen=6))
                history.append((stamp, flat_pose))
                estimate = self.agreeing_fixture_pose(history, stamp - .65)
                if (estimate is not None and name != anchor
                        and (quality >= self.seen.get(name, (-math.inf, 0))[1] or name not in self.fixtures)):
                    self.fixtures[name] = estimate
            else:
                self.objects[name] = world
                self.object_history.setdefault(name, deque(maxlen=12)).append((stamp, world))
                self.object_observations[name] = stamp, pose
            self.seen[name] = stamp, quality

    @staticmethod
    def agreeing_fixture_pose(history, since):
        poses = [pose for stamp, pose in history if stamp > since]
        if len(poses) < 2:
            return None
        position, rotation = poses[-1]
        previous, previous_rotation = poses[-2]
        delta = rotation.inv() * previous_rotation
        if np.linalg.norm(position - previous) > .065 or delta.magnitude() > .17:
            return None
        return (position + previous) / 2, rotation * Rotation.from_rotvec(delta.as_rotvec() / 2)

    def stable_fixture_poses(self, since):
        """Return agreeing fixture observations newer than the supplied time."""
        fresh = {}
        for name, history in self.fixture_observations.items():
            pose = self.agreeing_fixture_pose(history, since)
            if pose is not None:
                fresh[name] = pose
        return fresh

    def stable_object_pose(self, name, since, now, accepts):
        """Use agreeing RGB-D measurements on the expected support surface."""
        measurements = [(stamp, pose) for stamp, pose in self.object_history.get(name, ())
                        if stamp >= since and -.04 <= now - stamp <= 1.5 and accepts(pose)]
        for (previous_stamp, previous), (stamp, pose) in reversed(list(zip(measurements, measurements[1:]))):
            delta, turn = relative(previous, pose)
            if stamp - previous_stamp <= .55 and np.linalg.norm(delta) <= .022 and turn.magnitude() <= .16:
                return pose
        return None

    def reconcile_dock_fixtures(self, cached, before, after, fresh, anchor):
        """Use one consistent transform for the fixtures the camera has not reobserved."""
        map_shift = relative(after, before)
        projected = compose(map_shift, cached[anchor])
        observed = fresh[anchor]
        error = math.dist(projected[0][:2], observed[0][:2])
        turn_error = abs(math.remainder(yaw_of(observed[1]) - yaw_of(projected[1]), math.tau))
        use_visual = error > .12 or turn_error > math.radians(12)
        shift = map_shift
        if use_visual:
            # The anchor is a fixed fixture measured before departure and again at rest.
            # Rebase the old layout as a unit. Do not move its height with a noisy tag measurement.
            old_pos, old_turn = cached[anchor]
            new_pos, new_turn = observed
            rotation = Rotation.from_euler('z', yaw_of(new_turn) - yaw_of(old_turn))
            offset = new_pos - rotation.apply(old_pos)
            offset[2] = 0.
            shift = offset, rotation
        for name, odom_pose in cached.items():
            if name not in fresh:
                self.fixtures[name] = compose(shift, odom_pose)
        self.fixtures.update(fresh)
        return error, turn_error, use_visual

    def visible(self, name, now, *, age=.40):
        seen = self.seen.get(name)
        return seen is not None and -.04 <= now - seen[0] <= age

    def on_scan(self, message):
        stamp = stamp_seconds(message.header.stamp)
        if stamp <= self.scan_stamp:
            return
        distances = np.asarray(message.ranges)
        angles = message.angle_min + np.arange(len(distances)) * message.angle_increment
        mask = np.isfinite(distances) & (distances >= message.range_min) & (distances < message.range_max - .01)
        rays = np.c_[distances[mask] * np.cos(angles[mask]), distances[mask] * np.sin(angles[mask]),
                     np.zeros(np.count_nonzero(mask))]
        points = self.laser[0] + self.laser[1].apply(rays)
        self.scan = points[~np.all(np.abs(points[:, :2]) <= DOCK_CLEARANCE, axis=1)]
        self.scan_stamp = stamp
        # Collision checks use the raw scan in the base frame and do not need odometry.
        # Only the accumulated obstacle grid needs a synchronized pose.
        odom = self.odom_at(stamp)
        if odom is None:
            return
        xy = odom[0] + odom[1].apply(self.scan)
        for x, y in set(map(tuple, np.rint(xy[:, :2] / .10).astype(int))):
            count, _ = self.scan_cells.get((x, y), (0, stamp))
            self.scan_cells[x, y] = count + 1, stamp
        self.scan_cells = {key: value for key, value in self.scan_cells.items() if stamp - value[1] < 90.0}
        self.scan_grid_stamp = stamp

    def laser_boxes(self, known, *, max_age=90.0, merge_clusters=True):
        cells = set()
        for (x, y), (count, stamp) in self.scan_cells.items():
            if count < 2 or self.scan_stamp - stamp >= max_age:
                continue
            world = compose(self.correction, (np.array([.1 * x, .1 * y, .30]), IDENTITY))[0]
            if not any(np.all(np.abs(relative(pose, (world, IDENTITY))[0][:2]) <= np.asarray(size[:2]) / 2 + .16)
                       for _, size, pose in known):
                cells.add((round(world[0] / .10), round(world[1] / .10)))
        boxes = []
        # Preserve the free space between measured returns, including inside concave clusters.
        if not merge_clusters:
            for y, row in groupby(sorted((y, x) for x, y in cells), key=lambda cell: cell[0]):
                for _, run in groupby(enumerate(row), key=lambda entry: entry[1][1] - entry[0]):
                    columns = [cell[1] for _, cell in run]
                    low, high = columns[0], columns[-1]
                    center = np.array([.05 * (low + high), .10 * y, .30])
                    boxes.append((f'lidar_obstacle_{len(boxes)}', [.10 * (high - low) + .11, .11, .60],
                                  (center, IDENTITY)))
            return boxes
        while cells:
            cluster = [cells.pop()]
            for x, y in cluster:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    neighbor = x + dx, y + dy
                    if neighbor in cells:
                        cells.remove(neighbor)
                        cluster.append(neighbor)
            low, high = np.min(cluster, axis=0) * .10, np.max(cluster, axis=0) * .10
            center = np.r_[(low + high) / 2, .30]
            size = np.r_[high - low + .11, .60]
            boxes.append((f'lidar_obstacle_{len(boxes)}', size, (center, IDENTITY)))
        return boxes

    def motion_blocker(self, linear, angular):
        """Return the nearest laser hit in the predicted footprint, in current base coordinates."""
        for ahead in (.16, .32, .48):
            rotation = Rotation.from_euler('z', angular * ahead)
            points = rotation.inv().apply(self.scan - [linear * ahead, 0., 0.])
            inside = np.all(np.abs(points[:, :2]) < DOCK_CLEARANCE, axis=1)
            if np.any(inside):
                hits = self.scan[inside, :2]
                return hits[np.argmin(np.linalg.norm(hits, axis=1))]
        return None


def green_top_center(top):
    """只在绿块的大部分顶面可见时估计中心，拒绝半遮挡轮廓。"""
    if len(top) < 60:
        return None
    # 腕部斜视会同时看到顶面和侧面。先取最高平面，再估计中心，
    # 否则混合侧面后取 Z 中点会使抓取高度系统性偏低约 10mm。
    top_height = np.percentile(top[:, 2], 95)
    surface = top[np.abs(top[:, 2]-top_height) <= .003]
    if len(surface) < 60:
        return None
    low, high = np.percentile(surface, [5, 95], axis=0)
    extents = np.sort(high[:2] - low[:2])
    if not np.all(extents >= [.032, .060]) or np.any(extents > .12):
        return None
    center = (low + high) / 2
    center[2] = top_height - .045
    return center


class GreenBlockFeedback:
    """用 RGB-D 提取绿块；腕部相机按图像时间匹配机械臂位姿。"""

    def __init__(self, perception, calibration, *, sensor_name='room_wrist_rgbd', flange_history=None):
        self.vision = perception
        model = ET.parse(calibration)
        parent = next(g for g in model.findall('gazebo')
                      if g.find(f"sensor[@name='{sensor_name}']") is not None)
        sensor = parent.find(f"sensor[@name='{sensor_name}']")
        self.parent_frame = parent.get('reference')
        self.flange_history = flange_history
        self.near = float(sensor.findtext('camera/clip/near', '0.15'))
        mount = sdf_pose(sensor)
        if self.parent_frame == 'room_wrist_camera':
            mount = wrist_camera_mount(calibration)
            self.parent_frame = 'arm_0_end_effector_link'
        self.camera = compose(mount, (np.zeros(3), Rotation.from_euler('xyz', [-math.pi/2, 0., -math.pi/2])))
        self.rgb = self.depth = self.intrinsics = self.observation = None
        self.rgb_frames = deque(maxlen=5)
        self.depth_frames = deque(maxlen=5)
        self.reference = None
        self.max_offset = .065
        self.previous = None
        self.processed = -math.inf
        self.diagnostic = '等待图像'

    def camera_at(self, stamp):
        base = self.vision.odom_at(stamp)
        if base is None:
            return None
        if self.parent_frame == 'base_link':
            return compose(base, self.camera)
        if self.parent_frame != 'arm_0_end_effector_link' or not self.flange_history:
            return None
        joint_stamp, flange = min(self.flange_history, key=lambda frame: abs(frame[0] - stamp))
        if abs(joint_stamp - stamp) > .08:
            return None  # 不用当前腕姿去变换旧图像。
        return compose(compose(base, flange), self.camera)

    def on_info(self, message):
        self.intrinsics = np.asarray(message.k).reshape(3, 3)

    def on_image(self, message, *, depth):
        stamp = stamp_seconds(message.header.stamp)
        if depth:
            self.depth = stamp, self.vision.bridge.imgmsg_to_cv2(message, '32FC1')
            self.depth_frames.append(self.depth)
        else:
            self.rgb = stamp, self.vision.bridge.imgmsg_to_cv2(message, 'rgb8')
            self.rgb_frames.append(self.rgb)
        if self.reference is None or self.rgb is None or self.depth is None or self.intrinsics is None:
            self.diagnostic = '等待参考、彩色、深度或内参'
            return
        paired = None
        self.diagnostic = '等待同步图像'
        for stamp,rgb in reversed(self.rgb_frames):
            if stamp <= self.processed:
                continue
            depth_stamp,metric = min(self.depth_frames,key=lambda frame:abs(frame[0]-stamp))
            if abs(depth_stamp-stamp) > .045:
                continue
            camera = self.camera_at(stamp)
            if camera is None:
                self.diagnostic = '等待同期相机位姿'
                continue
            paired = stamp,rgb,metric,camera
            break
        if paired is None:
            return
        stamp,rgb,metric,camera = paired
        self.processed = stamp
        k = self.intrinsics
        expected, _ = relative(camera, (self.reference, Rotation.identity()))
        if expected[2] <= self.near or k[0, 0] <= 0 or k[1, 1] <= 0:
            self.diagnostic = '参考点不在相机前方'
            return
        u, v, _ = k @ (expected / expected[2])
        radius = math.ceil(max(.10, self.max_offset + .035) * k[0, 0] / expected[2])
        x0, x1 = max(0, int(u)-radius), min(rgb.shape[1], int(u)+radius+1)
        y0, y1 = max(0, int(v)-radius), min(rgb.shape[0], int(v)+radius+1)
        if x0 >= x1 or y0 >= y1:
            self.diagnostic = '参考点在视野外'
            return
        hsv = self.vision.cv2.cvtColor(rgb[y0:y1, x0:x1], self.vision.cv2.COLOR_RGB2HSV)
        green = self.vision.cv2.inRange(hsv, (45, 75, 42), (91, 255, 255))
        row, col = np.nonzero(green)
        z = metric[y0+row, x0+col]
        valid = np.isfinite(z) & (np.abs(z-expected[2]) < .12)
        z, row, col = z[valid], row[valid], col[valid]
        points = np.c_[(col+x0-k[0, 2])*z/k[0, 0], (row+y0-k[1, 2])*z/k[1, 1], z]
        world = camera[0] + camera[1].apply(points)
        # The visible top is 45 mm above the box center before lifting.
        top = world[np.abs(world[:, 2] - self.reference[2] - .045) < .020]
        # 要看到大部分顶面，不能把被夹爪遮住的半块轮廓当成中心漂移。
        center = green_top_center(top)
        if center is None:
            self.diagnostic = f'顶面不完整({len(top)}/{len(world)})'
            return
        if np.linalg.norm(center - self.reference) < self.max_offset:
            self.previous = self.observation
            self.observation = stamp, center
            self.diagnostic = '已确认'
        else:
            self.diagnostic = f'参考偏移 {np.linalg.norm(center-self.reference)*100:.1f} cm'
