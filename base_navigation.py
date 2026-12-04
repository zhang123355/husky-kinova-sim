"""抓放工位附近的几何规划与精停工具。

Nav2 负责地图上的长距离移动；本文件负责最后约 1–2 m 的工位交接。
它会根据工位实测位姿生成多个停车位，检查机械臂可达性、车体旋转空间、
直线进站/倒车退出通道，并在直达不可行时用 A* 生成网格路线。
"""
import heapq
import math
from dataclasses import dataclass

import numpy as np


GRID = 0.05
TURN_CLEARANCE = 0.64
ROUTE_PADDING = 0.035
STAGING = (-0.27, 0.0)
DOCK_CLEARANCE = (0.52, 0.38)  # Longitudinal and lateral half extents with small tracking margins.
DOCK_STOP_X = -0.017
DOCK_ENTRY_OFFSET = 0.075
DOCK_CENTER_TOLERANCE = 0.005
DOCK_DIRECT_ENTRY_OFFSET = 0.015
NAV_HANDOFF_TOLERANCE = 0.08


class DockUnavailable(RuntimeError):
    pass


class DockStartBlocked(DockUnavailable):
    def __init__(self, message, frame=None):
        super().__init__(message)
        self.frame = frame


class DockReachUnavailable(DockUnavailable):
    pass


class DockAdvanceBlocked(RuntimeError):
    pass


class DockPoseBlocked(DockAdvanceBlocked):
    pass


@dataclass(frozen=True)
class DockRoute:
    waypoints: list
    connector: np.ndarray | None = None


@dataclass(frozen=True)
class DockFrame:
    origin: np.ndarray
    yaw: float

    def local(self, point):
        dx, dy = np.asarray(point) - self.origin
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def world(self, point):
        x, y = point
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.origin + np.array([c * x - s * y, s * x + c * y])

    def obstacles(self, boxes):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        axes = np.array([[c, s, 0], [-s, c, 0]])
        return [(self.local(center[:2]), np.abs(axes @ rotation.as_matrix()) @ (np.asarray(size) / 2))
                for _, size, (center, rotation) in boxes]


def choose_dock(start, yaw, outward, edge_center, working_points, boxes, clearance, *, use_map=False,
                previous_handoffs=(), wide_lateral=False, rejected_stops=(), preferred_points=(),
                require_turn_exit=False):
    """在工位可操作边上采样停车位，综合机械臂伸手距离和车体通道选最优解。"""
    """Choose a reachable dock on the working face of a sensed fixture."""
    outward = np.asarray(outward)
    tangent = np.array([-outward[1], outward[0]])
    facing = math.atan2(-outward[1], -outward[0])
    start = np.asarray(start)
    candidates = []
    unreachable = blocked = no_route = rejected = start_blocked = no_exit = 0
    blocked_frame = None
    route_error = ''
    corridor_blockers = {}
    standard_offsets = [(gap, shift) for gap in (0., .02, .04) for shift in (0., -.03, .03, -.06, .06)]
    lateral_shifts = (0., -.03, .03, -.06, .06, -.09, .09, -.12, .12)
    if wide_lateral:
        lateral_shifts += (-.18, .18, -.24, .24, -.30, .30)
    extra_offsets = [(gap, shift) for gap in (0., .02, .04, .06, .08, .10)
                     for shift in lateral_shifts
                     if (gap, shift) not in standard_offsets]

    def reachable(dock, points):
        offsets = (dock.local(point) - [DOCK_STOP_X, 0.] for point in points)
        return all(0.38 <= x <= 0.80 and abs(y) <= 0.47 for x, y in offsets)

    for index, (offset, shift) in enumerate(standard_offsets + extra_offsets):
        if index == len(standard_offsets) and any(not misses_preferred for misses_preferred, _, _ in candidates):
            break
        gap = clearance + offset
        stop = edge_center + outward * (DOCK_CLEARANCE[0] + gap) + tangent * shift
        if any(math.dist(stop, prior) < .04 for prior in rejected_stops):
            rejected += 1
            continue
        dock = DockFrame(stop + outward * DOCK_STOP_X, facing)
        # Keep the manipulable points within the commissioned arm workspace.
        if not reachable(dock, working_points):
            unreachable += 1
            continue
        local_start = dock.local(start)
        local_yaw = heading_error(yaw, facing)
        obstacles = dock.obstacles(boxes)
        if not clear_segment(STAGING, (DOCK_STOP_X, 0.), obstacles, DOCK_CLEARANCE):
            blocked += 1
            for (name, _, (center, _)), obstacle in zip(boxes, obstacles):
                if not clear_segment(STAGING, (DOCK_STOP_X, 0.), (obstacle,), DOCK_CLEARANCE):
                    label = f'{name} ({center[0]:.2f}, {center[1]:.2f})'
                    corridor_blockers[label] = corridor_blockers.get(label, 0) + 1
            continue
        if require_turn_exit:
            # 从预计停靠位倒出之后，必须还能离开工位侧面的狭窄区域。
            # 只检查进得去，会在绿箱放下后把小车留在路障与工作台之间。
            try:
                exit_point, exit_yaw = plan_dock_exit(np.array([DOCK_STOP_X, 0.]), 0., obstacles)[-1]
                if not clear_segment(exit_point, exit_point, obstacles,
                                     (TURN_CLEARANCE + ROUTE_PADDING,) * 2):
                    turn_space_maneuver(exit_point, exit_yaw, obstacles, ())
            except DockUnavailable:
                no_exit += 1
                continue
        parked = dock_pose_acceptable(local_start, local_yaw)
        if (parked or can_join_dock(local_start, local_yaw, obstacles)) and not previous_handoffs:
            route = []
        elif use_map:
            approach = staging_approach(local_start, obstacles,
                                        previous=tuple(dock.local(point) for point in previous_handoffs))
            if approach is None:
                no_route += 1
                continue
            route = [approach, STAGING]
        else:
            try:
                planned = plan_route(local_start, obstacles, local_yaw)
                route = planned.waypoints
                if planned.connector is not None:
                    route = [*route, planned.connector]
            except RuntimeError as exc:
                no_route += 1
                route_error = str(exc)
                if isinstance(exc, DockStartBlocked):
                    start_blocked += 1
                    if blocked_frame is None:
                        blocked_frame = dock
                continue
        points = [local_start, *route, (DOCK_STOP_X, 0.)]
        cost = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        cost += 4 * abs(shift) + 3 * (gap - clearance)
        candidates.append((not reachable(dock, preferred_points), cost, dock))
    if not candidates:
        ranked = sorted(corridor_blockers, key=corridor_blockers.get, reverse=True)
        detail = f"阻挡最多的障碍 {'、'.join(ranked[:3])}。" if ranked else ''
        if rejected:
            detail += f'另有 {rejected} 个停靠点接近本轮已失败的位置。'
        if no_exit:
            detail += f'另有 {no_exit} 个停靠点缺少安全退出路线。'
        message = (f'未找到停靠点。机械臂不可达 {unreachable} 个，进站通道受阻 {blocked} 个，'
                   f'无进站路线 {no_route} 个。{detail}{route_error}')
        if start_blocked:
            raise DockStartBlocked(message, blocked_frame)
        if unreachable and not (blocked or no_route or no_exit):
            raise DockReachUnavailable(message)
        raise DockUnavailable(message)
    return min(candidates, key=lambda candidate: candidate[:2])[2]


def clear_segment(start, end, obstacles, clearance=(TURN_CLEARANCE, TURN_CLEARANCE)):
    for center, half_sizes in obstacles:
        entry, exit = 0.0, 1.0
        for a, b, origin, half, margin in zip(start, end, center, half_sizes, clearance):
            bounds = (origin - half - margin, origin + half + margin)
            if abs(b - a) < 1e-9:
                if not bounds[0] <= a <= bounds[1]:
                    break
                continue
            lower, upper = sorted((edge - a) / (b - a) for edge in bounds)
            entry, exit = max(entry, lower), min(exit, upper)
            if entry > exit:
                break
        else:
            return False
    return True


def turning_staging_point(obstacles, turn_clearance):
    """Align farther out when the nominal entry point fits a straight vehicle but not a turn."""
    for retreat in range(12):
        stage = (STAGING[0] - retreat * GRID, STAGING[1])
        if (clear_segment(stage, stage, obstacles, turn_clearance)
                and clear_segment(stage, (DOCK_STOP_X, 0.), obstacles, DOCK_CLEARANCE)):
            return np.asarray(stage)
    return None


def staging_candidates(start, obstacles, *, previous=()):
    """Rank handoff points with a clear approach into the docking aisle."""
    clearance = (TURN_CLEARANCE + .035,) * 2
    turning_point = turning_staging_point(obstacles, clearance)
    stage = np.asarray(STAGING) if turning_point is None else turning_point
    if (turning_point is not None and not previous and math.dist(start, stage) < .65
            and clear_segment(start, stage, obstacles, clearance)):
        return [start]
    offsets = ((-.45, 0.), (-.15, -.55), (-.15, .55), (0., -.55), (0., .55),
               (0., -1.15), (0., 1.15), (0., -1.35), (0., 1.35))
    # Leave room for the Nav2 goal tolerance before the precision controller takes over.
    goal_clearance = (clearance[0] + NAV_HANDOFF_TOLERANCE + GRID / 2,) * 2

    def safe_handoff(point):
        return (all(math.dist(point, prior) > .30 for prior in previous)
                and clear_segment(point, point, obstacles, goal_clearance))

    def distance(point):
        return math.dist(start, point) + math.dist(point, stage)

    nearest = sorted((stage + offset for offset in offsets), key=distance)
    direct, indirect = [], []
    for point in nearest:
        if not safe_handoff(point):
            continue
        if turning_point is not None:
            group = direct if clear_segment(point, stage, obstacles, clearance) else indirect
            group.append(point)
        elif connector_heading(point, stage, None, obstacles) is not None:
            direct.append(point)
    if turning_point is None:
        indirect = [point for point in sorted(connector_approaches(stage), key=distance)
                    if safe_handoff(point) and connector_heading(point, stage, None, obstacles) is not None]
    else:
        # A non-straight route can join the turning point via A*. The caller checks the
        # local route from the actual Nav2 endpoint before moving the vehicle.
        farther_out = ((-.70, -.85), (-.70, .85), (-1.10, 0.), (-1.1, -.7), (-1.1, .7))
        indirect.extend(point for offset in farther_out if safe_handoff(point := stage + offset))
    return direct + indirect


def staging_approach(start, obstacles, *, previous=()):
    candidates = staging_candidates(start, obstacles, previous=previous)
    return candidates[0] if candidates else None


def connector_approaches(destination):
    return (destination - length * footprint_axes(angle)[:, 0]
            for length in (.35, .55, .75, .95, 1.15, 1.35)
            for angle in (0., -.40, .40, -.75, .75, -1.1, 1.1, -1.55, 1.55, -1.8, 1.8))


def plan_route(start, obstacles, start_yaw=0.0):
    """从当前工位局部坐标规划到进站点；直达不通时调用 A* 绕行。"""
    if not clear_segment(STAGING, (DOCK_STOP_X, 0.0), obstacles, DOCK_CLEARANCE):
        raise RuntimeError('最终停靠通道被挡住。')
    stage = turning_staging_point(obstacles, (TURN_CLEARANCE + ROUTE_PADDING,) * 2)
    buffered = [(center, tuple(half + ROUTE_PADDING for half in sizes)) for center, sizes in obstacles]
    failure = RuntimeError('工位进站点外侧没有可以转向并直线进站的位置。')
    if stage is not None:
        try:
            return DockRoute(grid_route(start, tuple(stage), buffered, start_yaw))
        except RuntimeError as exc:
            failure = exc

    # The turn envelope can be blocked even when a particular entry heading and turn fit.
    destination = np.asarray(STAGING)
    origin = np.asarray(start)
    if connector_heading(origin, destination, start_yaw, obstacles) is not None:
        return DockRoute([], destination)
    if not clear_segment(start, start, buffered):
        raise DockStartBlocked('Husky 起点太靠近障碍，无法安全转向。')

    approaches = sorted(connector_approaches(destination),
                        key=lambda point: math.dist(start, point) + math.dist(point, destination))
    for point in approaches:
        if (not clear_segment(point, point, buffered)
                or connector_heading(point, destination, None, obstacles) is None):
            continue
        try:
            route = grid_route(start, tuple(point), buffered, start_yaw)
        except RuntimeError:
            continue
        return DockRoute(route, destination)
    raise failure


def grid_route(start, stage, obstacles, start_yaw):
    """在 5 cm 网格上运行 A*，随后删除可直连的中间点以缩短路线。"""
    if clear_segment(start, stage, obstacles):
        return [stage]

    # Grid edges are axis-aligned, so an interval overlap is sufficient for these steps.
    blocked = [((float(x) - hx - TURN_CLEARANCE) / GRID, (float(x) + hx + TURN_CLEARANCE) / GRID,
                (float(y) - hy - TURN_CLEARANCE) / GRID, (float(y) + hy + TURN_CLEARANCE) / GRID)
               for (x, y), (hx, hy) in obstacles]

    def cell(point):
        return tuple(round(coordinate / GRID) for coordinate in point)

    def xy(index):
        return tuple(coordinate * GRID for coordinate in index)

    def connected_cell(point):
        x, y = cell(point)
        if clear_segment(point, xy((x, y)), obstacles):
            return x, y
        if not clear_segment(point, point, obstacles):
            return None
        neighbors = ((x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
        return next((index for index in sorted(neighbors, key=lambda index: math.dist(point, xy(index)))
                     if clear_segment(point, xy(index), obstacles)), None)

    start_cell, goal = connected_cell(start), connected_cell(stage)
    if start_cell is None:
        raise DockStartBlocked('Husky 起点太靠近障碍，无法安全转向。')
    if goal is None:
        raise RuntimeError('工位进站点没有安全转向空间。')
    # Leave room to go around the outside of the inflated obstacles from either side.
    padding = TURN_CLEARANCE + 2 * GRID
    bounds = []
    for axis in range(2):
        lower = min([start[axis], stage[axis]] + [c[axis] - h[axis] for c, h in obstacles])
        upper = max([start[axis], stage[axis]] + [c[axis] + h[axis] for c, h in obstacles])
        bounds.append((math.floor((lower - padding) / GRID), math.ceil((upper + padding) / GRID)))
    (min_x, max_x), (min_y, max_y) = bounds

    # Search with heading so that two arrivals at the same cell can have different turn costs.
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    step_angle = math.tau / len(directions)
    turn_cost = 0.18  # Equivalent travel distance in metres per radian of turn.
    initial = start_cell, start_yaw
    came_from, costs = {}, {initial: 0.0}
    queue = [(0.0, 0.0, initial)]
    while queue:
        _, cost, state = heapq.heappop(queue)
        current, yaw = state
        if current == goal:
            break
        if cost != costs[state]:
            continue
        for direction, (dx, dy) in enumerate(directions):
            neighbor = current[0] + dx, current[1] + dy
            next_yaw = direction * step_angle
            successor = neighbor, next_yaw
            x, y = neighbor
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            turn = abs(heading_error(next_yaw, yaw))
            if neighbor == goal:
                turn += abs(heading_error(0.0, next_yaw))
            next_cost = cost + GRID + turn_cost * turn
            if next_cost >= costs.get(successor, math.inf):
                continue
            x0, x1 = min(current[0], x), max(current[0], x)
            y0, y1 = min(current[1], y), max(current[1], y)
            if any(x0 <= right and x1 >= left and y0 <= top and y1 >= bottom
                   for left, right, bottom, top in blocked):
                continue
            costs[successor] = next_cost
            came_from[successor] = state
            remaining = GRID * (abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1]))
            heapq.heappush(queue, (next_cost + remaining, next_cost, successor))
    else:
        raise RuntimeError(f'A* 从 ({start[0]:.2f}, {start[1]:.2f}) m 到工位未找到无碰撞路线。')

    path = [stage, xy(goal)]
    while state != initial:
        path.append(xy(state[0]))
        state = came_from[state]
    path.extend((xy(start_cell), tuple(start)))
    path.reverse()
    route = []
    index = 0
    while index < len(path) - 1:
        following = len(path) - 1
        while not clear_segment(path[index], path[following], obstacles):
            following -= 1
        route.append(path[following])
        index = following
    return route


def heading_error(target, yaw):
    return math.remainder(target - yaw, math.tau)


def track_waypoint(position, yaw, waypoint, tolerance):
    delta = np.asarray(waypoint) - position
    distance = np.linalg.norm(delta)
    if distance <= tolerance:
        return None
    angle = heading_error(math.atan2(delta[1], delta[0]), yaw)
    speed = min(0.22, max(0.035, 0.75 * distance)) if abs(angle) < 0.13 else 0.0
    return speed, float(np.clip(1.8 * angle, -0.65, 0.65))


def dock_heading(position):
    x, y = position
    # Once centred, hold the planned straight approach instead of steering after small offsets.
    if abs(y) <= DOCK_CENTER_TOLERANCE:
        return 0.0
    distance = max(0.0, DOCK_STOP_X - x)
    # Use enough steering to return to the centreline, then straighten by the table.
    limit = min(0.42, 2.4 * distance, 15.0 * distance**2)
    return float(np.clip(math.atan2(-1.6 * y, max(distance, 0.075)), -limit, limit))


def dock_footprint(yaw):
    a, b = DOCK_CLEARANCE
    turn = abs(yaw)
    return (a * math.cos(turn) + b * math.sin(turn),
            a * math.sin(turn) + b * math.cos(turn))


def footprint_clear(position, axes, half_sizes, obstacles):
    """Separate a rotated footprint from each obstacle on either rectangle's axes."""
    extent = np.abs(axes) @ half_sizes
    for center, size in obstacles:
        delta = center - position
        if (np.all(np.abs(delta) <= size + extent)
                and np.all(np.abs(axes.T @ delta) <= half_sizes + np.abs(axes.T) @ size)):
            return False
    return True


def footprint_axes(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def reverse_segment_clear(start, end, yaw, obstacles):
    """Check a straight retreat, allowing an existing front margin overlap to shrink."""
    axes = footprint_axes(yaw)
    half_sizes = np.asarray(DOCK_CLEARANCE)
    advance = axes[:, 0]
    backwards = np.dot(start - end, advance)
    swept = half_sizes + np.abs(axes.T @ (end - start)) / 2
    for obstacle in obstacles:
        if footprint_clear((start + end) / 2, axes, swept, (obstacle,)):
            continue
        center, size = obstacle
        # All of this obstacle is in front, and the footprint is already inside its margin.
        # A backwards translation on the same heading cannot introduce a deeper overlap.
        if not (backwards > 0. and abs(np.dot(end - start, axes[:, 1])) < 1e-6
                and np.dot(center - start, advance) > np.dot(size, np.abs(advance))
                and not footprint_clear(start, axes, half_sizes, (obstacle,))):
            return False
    return True


def dock_rotation_clear(position, start_yaw, end_yaw, obstacles):
    turn = heading_error(end_yaw, start_yaw)
    steps = max(1, math.ceil(abs(turn) / .04))
    # Inflate each sample by the maximum corner travel between it and its nearest unsampled pose.
    padding = math.hypot(*DOCK_CLEARANCE) * abs(turn) / (2 * steps)
    half_sizes = np.asarray(DOCK_CLEARANCE) + padding
    return all(footprint_clear(position, footprint_axes(yaw), half_sizes, obstacles)
               for yaw in np.linspace(start_yaw, start_yaw + turn, steps + 1))


def connector_heading(start, end, yaw, obstacles):
    travel = end - start
    if np.linalg.norm(travel) < .025:
        return None
    heading = math.atan2(travel[1], travel[0])
    if (reverse_segment_clear(start, end, heading, obstacles)
            and (yaw is None or dock_rotation_clear(start, yaw, heading, obstacles))
            and dock_rotation_clear(end, heading, dock_heading(end), obstacles)):
        return heading
    return None


def straight_turn_space(start, yaw, obstacles, excluded=(), *, steps=14):
    """Find the nearest straight move that leaves space for the local route planner to turn."""
    direction = footprint_axes(yaw)[:, 0]
    turn_clearance = (TURN_CLEARANCE + ROUTE_PADDING + .02,) * 2
    for step in range(1, steps + 1):
        for backward in (True, False):
            if backward in excluded:
                continue
            end = start + (.04 * step * (-1 if backward else 1)) * direction
            heading = yaw if backward else yaw + math.pi
            if (clear_segment(end, end, obstacles, turn_clearance)
                    and reverse_segment_clear(start, end, heading, obstacles)):
                return end, backward
    raise DockUnavailable('当前车头方向前后都没有可直达的安全转向空间。')


def turn_space_maneuver(start, yaw, obstacles, rejected):
    """Prefer straight motion, then try a collision-checked turn followed by a straight leg."""
    candidates = []
    for offset in (0., -.16, .16, -.32, .32, -.55, .55, -.85, .85, -1.15, 1.15):
        heading = yaw + offset
        if offset and not dock_rotation_clear(start, yaw, heading, obstacles):
            continue
        excluded = [backward for prior, backward in rejected if abs(heading_error(heading, prior)) <= .12]
        try:
            end, backward = straight_turn_space(start, heading, obstacles, excluded, steps=20)
        except DockUnavailable:
            continue
        if not offset:
            return end, heading, backward
        candidates.append((math.dist(start, end) + .25 * abs(offset), end, heading, backward))
    if not candidates:
        raise DockUnavailable('当前位置的直退和斜退都无法安全到达可转向区域。')
    _, end, heading, backward = min(candidates, key=lambda candidate: candidate[0])
    return end, heading, backward


def plan_dock_exit(start, yaw, obstacles):
    """规划离开狭窄工位的倒车路线，必要时先找转向空间再斜退。"""
    """Find a straight or angled reverse route back to space available for navigation."""
    if start[0] <= STAGING[0]:
        return []
    if abs(yaw) > .60:
        raise DockUnavailable('底盘朝向偏离工位出口，无法直接倒出。')
    start = np.asarray(start)
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    straight = start - (start[0] - STAGING[0]) / direction[0] * direction
    if abs(straight[1]) <= .065 and reverse_segment_clear(start, straight, yaw, obstacles):
        return [(straight, yaw)]

    candidates = []
    for retreat in (0., .04, .08, .12, .16, .20):
        pivot = start - retreat * direction
        if retreat and not reverse_segment_clear(start, pivot, yaw, obstacles):
            break
        for heading in (-.20, .20, -.38, .38, -.55, .55):
            if not dock_rotation_clear(pivot, yaw, heading, obstacles):
                continue
            for x in (STAGING[0], STAGING[0] - .08, STAGING[0] - .16):
                distance = (pivot[0] - x) / math.cos(heading)
                if distance <= .025:
                    continue
                end = pivot - distance * np.array([math.cos(heading), math.sin(heading)])
                if (dock_rotation_clear(end, heading, 0., obstacles)
                        and reverse_segment_clear(pivot, end, heading, obstacles)):
                    legs = [(pivot, yaw)] if retreat else []
                    legs.append((end, heading))
                    candidates.append((retreat + distance + .15 * abs(heading - yaw), legs))
                    break
    if not candidates:
        raise DockUnavailable('工位出口没有通过碰撞检查的直退或斜退路线。')
    return min(candidates, key=lambda candidate: candidate[0])[1]


def dock_pose_acceptable(position, yaw):
    x, y = position
    # An obstacle can stop a well-aligned base slightly short of the nominal pose.
    # MoveIt plans from the measured base pose after stopping.
    short_and_centered = DOCK_STOP_X - .025 <= x <= DOCK_STOP_X and abs(y) <= .010
    return abs(yaw) <= .04 and (np.linalg.norm(position) <= .025 or short_and_centered)


def can_join_dock(position, yaw, obstacles):
    x, y = position
    # Steering fades near the fixture. Start on the centreline if a lateral correction is still needed.
    return (STAGING[0] - 0.04 <= x <= DOCK_STOP_X and abs(y) <= DOCK_DIRECT_ENTRY_OFFSET
            and abs(yaw) <= 0.50 and clear_segment(position, position, obstacles, dock_footprint(yaw)))


def dock_command(position, yaw, obstacles):
    """近场精停控制器：输入局部位姿，输出本周期线速度和角速度。"""
    x, y = position
    distance = DOCK_STOP_X - x
    desired_heading = dock_heading(position)
    turn = max(abs(yaw), abs(desired_heading))
    clearance = dock_footprint(turn)
    if (abs(y) > DOCK_ENTRY_OFFSET or abs(yaw) > 0.50
            or not clear_segment(position, position, obstacles, clearance)):
        raise DockPoseBlocked(f'底盘超出最终停靠通道，已停车。实测 x={x:.3f} m，'
                              f'横向偏差 {1000 * y:+.0f} mm，朝向 {math.degrees(yaw):+.1f}°。')
    if distance <= 0:
        return 0.0, 0.0

    error = heading_error(desired_heading, yaw)
    heading_tolerance = 0.028 if distance < 0.040 else 0.06
    angular = float(np.clip(2.4 * error, -0.35, 0.35)) if abs(error) > 0.012 else 0.0
    if abs(error) > heading_tolerance:
        return 0.0, angular

    speed = min(0.038, max(0.023, 0.6 * distance))
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    # Shorten the swept segment only when reducing the speed, leaving time to brake.
    for scale in ((1.0, 0.5, 0.25) if distance <= 0.06 else (1.0,)):
        linear = scale * speed
        lookahead = min(0.028, distance + 0.006, 0.75 * linear)
        if clear_segment(position, position + lookahead * direction, obstacles, clearance):
            return linear, angular

    # Near the table, straightening reduces the forward extent of a rotated footprint.
    if distance <= 0.06 and abs(yaw) > 0.012:
        return 0.0, -2.4 * yaw
    if angular and abs(desired_heading) < abs(yaw):
        return 0.0, angular
    raise DockAdvanceBlocked(f'精停前向通道不足，底盘已停车。实测 x={x:.3f} m，'
                             f'距目标还有 {1000 * distance:.0f} mm，'
                             f'横向偏差 {1000 * y:+.0f} mm，朝向 {math.degrees(yaw):+.1f}°。')

