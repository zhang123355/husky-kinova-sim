"""移动补偿、腕部相机时序和相机实体碰撞的回归检查。"""
from collections import deque
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import time
import shlex
import struct
from xml.etree import ElementTree as ET

import numpy as np
from action_msgs.msg import GoalStatus
from scipy.spatial.transform import Rotation
from base_navigation import DockStartBlocked
from moving_grasp import (MovingGrasp, GRIP_PADS, longitudinal_integral, reverse_stand_envelope,
                          insertion_target, rolling_entry_geometry, rebased_phase_time, home_alignment_ready)
from mapping_sensors import MappingSensors
from room_search import RoomSearch, lane_corridor_free, lane_merge_poses
from pick_carton import (ARM_JOINTS, APPROACH_SEED, BASE, CartonPick, IncompleteCartesianPath,
                         PregraspUnavailable, MODEL, GRIPPER_JOINT, YELLOW, side_grasp_pose)
from workcell_perception import GreenBlockFeedback, JointChain, compose, relative, simulation_robot, green_top_center, WristCameraPoses, camera_look_at_flange, wrist_camera_mount

ROOT = Path(__file__).resolve().parent


class MovingGraspTests(unittest.TestCase):
    def test_placement_feedback_reports_the_object_in_the_measured_base_frame(self):
        item = np.array([3., 2., .5]), Rotation.identity()
        fixture = np.array([2., 2., .48]), Rotation.identity()
        model = np.array([3., 1., .1]), Rotation.from_euler('z', np.pi / 2)
        base = np.array([.1, 0., 0.]), Rotation.identity()

        def transform(name, pose):
            p, q = pose[0], pose[1].as_quat()
            return SimpleNamespace(
                child_frame_id=name,
                transform=SimpleNamespace(translation=SimpleNamespace(x=p[0], y=p[1], z=p[2]),
                                          rotation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3])),
            )

        node = SimpleNamespace(sensor_grip=None, placement_check=(YELLOW, 'rack', (np.zeros(3), Rotation.identity())),
                               get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10**9)))
        poses = ((YELLOW, item), ('rack', fixture), (MODEL, model), (BASE, base))
        CartonPick.on_validation_feedback(node, SimpleNamespace(transforms=[transform(*pose) for pose in poses]))
        stamp, shelf_relative, base_relative = node.placement_feedback
        self.assertEqual(stamp, 1.)
        np.testing.assert_allclose(shelf_relative[0], [1., 0., .02], atol=1e-8)
        np.testing.assert_allclose(base_relative[0], [.9, 0., .4], atol=1e-8)

    def test_full_return_replans_with_nav2_after_local_exit_is_blocked(self):
        from geometry_msgs.msg import PoseStamped

        steps = []
        pose = PoseStamped()
        pose.pose.orientation.w = 1.
        home = SimpleNamespace(pose=pose)
        dock = object()

        def blocked(_target, guard):
            guard()
            raise DockStartBlocked('返程转向空间不足', None)

        def navigate(_navigator, goal, _description, *, guard, **_kwargs):
            self.assertIs(goal, home)
            guard()
            steps.append('Nav2')
            return SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED)

        node = SimpleNamespace(
            get_logger=lambda: SimpleNamespace(info=lambda _: None, warning=lambda _: None),
            move_to_arm_joints=lambda *_args: None,
            require_valid_carry_state=lambda _: None,
            perception=SimpleNamespace(flange=SimpleNamespace(pose=lambda _: object())),
            require_stowed_arm=lambda _: None,
            wait_for_base_feedback=lambda **_kwargs: None,
            back_out_to_staging=lambda _dock, _guard: steps.append('倒出'),
            clear_rack_for_return=blocked,
            measured_base=lambda: (np.zeros(2), 0.),
            map_from_odom=lambda: (np.zeros(3), Rotation.identity()),
            update_workcell_geometry=lambda: None,
            navigation_boxes=lambda: [],
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: pose.header.stamp)),
            set_nav_drive=steps.append,
            navigator=object(),
            send_goal=navigate,
            send_base_speed=lambda: None,
            cancel_active_navigation=lambda: None,
            confirm_return_pose=lambda _target, _guard: steps.append('复核'),
        )
        CartonPick.return_to_start(node, home, dock)
        self.assertEqual(steps, ['倒出', True, 'Nav2', False, '复核'])

    def test_incomplete_pick_approach_retracts_before_requesting_another_dock(self):
        positions = []

        def straight(target, description, **_kwargs):
            positions.append(target[0])
            if description.startswith('沿水平方向'):
                raise IncompleteCartesianPath('水平方向轨迹不完整')

        node = SimpleNamespace(
            map_navigation=True,
            perception=None,
            item=YELLOW,
            poses={},
            record_workcell=lambda: None,
            move_to_tool_pose=lambda *_args, **_kwargs: None,
            confirm_tool=lambda *_args, **_kwargs: None,
            move_straight=straight,
            get_logger=lambda: SimpleNamespace(info=lambda _message: None),
        )
        target = np.array([.70, 0., .50]), Rotation.identity()
        with self.assertRaises(PregraspUnavailable):
            CartonPick.pick_current_item(node, observed_target=target)
        self.assertEqual(len(positions), 3)
        np.testing.assert_allclose(positions[2] - positions[0], [0., 0., .10], atol=1e-8)

    def test_home_rechecks_heading_after_amcl_updates_during_turn(self):
        heading = 12.
        turn_commands = []
        transforms = iter((0., 5.7, 5.7))

        def turn(yaw, guard, *, tolerance):
            nonlocal heading
            guard()
            turn_commands.append(np.degrees(yaw))
            heading = np.degrees(yaw)
            return True

        def wait(condition, *_args, **_kwargs):
            self.assertTrue(condition())

        node = SimpleNamespace(
            wait_for_base_feedback=lambda **_kwargs: None,
            wait_for=wait,
            base_feedback_ready=lambda: True,
            base_motion=(0., 0.),
            measured_base=lambda: (np.array([.022, 0.]), np.radians(heading)),
            map_from_odom=lambda: (np.zeros(3), Rotation.from_euler('z', next(transforms), degrees=True)),
            turn_camera_toward=turn,
            get_logger=lambda: SimpleNamespace(info=lambda _message: None),
        )
        CartonPick.confirm_return_pose(node, (np.zeros(3), Rotation.identity()), lambda: None)
        np.testing.assert_allclose(turn_commands, [0., -5.7], atol=1e-8)

    def test_small_carton_grasp_keeps_pads_and_native_fingers_above_pocket_rim(self):
        scene=ET.parse(ROOT/'worlds/husky_training.sdf')
        carton=scene.find("world/model[@name='pick_carton']/link/collision/geometry/box/size")
        height=float(carton.text.split()[2])
        table=scene.find("world/model[@name='placement_table']")
        def top(collision):
            return float(collision.findtext('pose','0 0 0').split()[2])+float(collision.findtext('geometry/box/size').split()[2])/2
        floor=top(table.find("link/collision[@name='pocket_floor']"))
        rim=max(top(c) for c in table.findall('link/collision') if c.get('name').startswith('rim_'))
        grasp=side_grasp_pose((np.array([0.,0.,floor+height/2]),Rotation.identity()))
        robot=simulation_robot(ROOT/'clearpath');joints={j.get('name'):j for j in robot.findall('joint')}
        values={name:0. for name in ARM_JOINTS};values[GRIPPER_JOINT]=.435
        def resolve(name):
            if name not in values:
                mimic=joints[name].find('mimic')
                values[name]=(0. if mimic is None else resolve(mimic.get('joint'))*float(mimic.get('multiplier','1'))+float(mimic.get('offset','0')))
            return values[name]
        for name,joint in joints.items():
            if joint.get('type')!='fixed':resolve(name)
        flange=JointChain(robot,'arm_0_end_effector_link').pose(values)
        for side in ('left','right'):
            name=f'arm_0_gripper_{side}_carton_pad'
            local=relative(flange,JointChain(robot,name).pose(values))
            world=compose(grasp,local)
            size=np.fromstring(robot.find(f"link[@name='{name}']/collision/geometry/box").get('size'),sep=' ')
            corners=np.array([[x,y,z] for x in (-size[0]/2,size[0]/2) for y in (-size[1]/2,size[1]/2) for z in (-size[2]/2,size[2]/2)])
            self.assertGreater((world[0]+world[1].apply(corners))[:,2].min(),rim+.002)
            name=f'arm_0_gripper_{side}_finger_dist_link'
            collision=robot.find(f"link[@name='{name}']/collision")
            mesh=collision.find('geometry/mesh');uri=mesh.get('filename')
            from ament_index_python.packages import get_package_share_directory
            package,filename=uri.removeprefix('package://').split('/',1)
            data=(Path(get_package_share_directory(package))/filename).read_bytes()
            count=struct.unpack_from('<I',data,80)[0]
            if len(data)==84+count*50:
                triangles=np.frombuffer(data,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84)
                vertices=triangles['v'].reshape(-1,3).astype(float)
            else:
                vertices=np.array([[float(x) for x in line.split()[1:]] for line in data.decode().splitlines() if line.strip().startswith('vertex ')])
            origin=collision.find('origin')
            if origin is not None:
                vertices=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')+Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).apply(vertices)
            native=compose(grasp,relative(flange,JointChain(robot,name).pose(values)))
            self.assertGreater((native[0]+native[1].apply(vertices))[:,2].min(),rim+.002)

    def test_pick_grip_requires_pad_contact_and_excludes_finger_edge_contact(self):
        finger='arm_0_gripper_left_finger_dist_link'
        node=SimpleNamespace(item='pick_carton',support_contact=('placement_table','pocket_floor'),contacts={},
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1_000_000_000)))
        def message(collision):
            return SimpleNamespace(contacts=[SimpleNamespace(
                collision1=SimpleNamespace(name='pick_carton::carton::box'),
                collision2=SimpleNamespace(name=f'{MODEL}::{finger}::{collision}'))])
        CartonPick.on_contacts(node,message('finger_collision'))
        self.assertFalse(node.contacts)
        CartonPick.on_contacts(node,message('arm_0_gripper_left_carton_pad_fixed_joint_lump__collision'))
        self.assertIn(finger,node.contacts)

    def test_contact_preload_waits_for_jaw_settling_before_lifting(self):
        state=SimpleNamespace(t=0.);commands=[]
        node=SimpleNamespace(item='pick_carton',poses={'pick_carton':(np.array([0.,0.,.6]),Rotation.identity())},
            joint_state=SimpleNamespace(name=[GRIPPER_JOINT],position=[.4]),
            grip_result=SimpleNamespace(done=lambda:False),touching_both=lambda _:True,
            command_gripper=lambda target,**kwargs:commands.append(target),
            get_logger=lambda:SimpleNamespace(info=lambda _:None),
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=int(state.t*1e9))))
        def wait(condition,timeout,_):
            while state.t<timeout:
                node.joint_state.position=[.4+min(.012,.02*state.t)]
                if condition():return
                state.t+=.05
            raise AssertionError('夹持未稳定')
        node.wait_for=wait
        CartonPick.verify_grip(node,0.,.5)
        self.assertEqual(len(commands),1)
        self.assertAlmostEqual(commands[0],.460)
        self.assertGreaterEqual(state.t,.85)

    def test_pick_camera_view_stays_fixed_on_workcell_when_parking_changes(self):
        table=(np.array([2.9,.02,.42]),Rotation.from_euler('z',.10))
        size=[.53,.74,.05];cameras=[]
        calibration=ROOT/'clearpath/room_grasp_camera.urdf.xacro'
        for xy,yaw in [([2.1,.1,0.],.05),([2.2,-.1,0.],-.10),([2.,0.,0.],.14)]:
            node=SimpleNamespace(poses={BASE:(np.array(xy),Rotation.from_euler('z',yaw))},
                update_workcell_geometry=lambda:None,work_surface=lambda _: (size,table),
                get_logger=lambda:SimpleNamespace(info=lambda _:None),
                move_to_tool_pose=lambda pose,_:cameras.append(compose(pose,wrist_camera_mount(calibration))))
            CartonPick.look_at_pick_surface(node)
        expected=table[0]+table[1].apply([-.44,-.12,.305])
        for camera in cameras:
            np.testing.assert_allclose(camera[0],expected,atol=1e-12)
            np.testing.assert_allclose(camera[1].as_matrix(),cameras[0][1].as_matrix(),atol=1e-12)

    def test_item_camera_search_requires_new_verified_measurements_despite_cached_pose(self):
        views=[]
        node=SimpleNamespace(poses={'pick_carton':object()},
            look_at_pick_surface=lambda item,side:views.append(side),
            wait_for_pick_observations=lambda required:['绿色纸箱'])
        with self.assertRaises(PregraspUnavailable):
            CartonPick.observe_pick_item(node,'pick_carton')
        self.assertEqual(views,[1.,-1.])

    def test_item_camera_search_uses_verified_pose_from_alternate_view(self):
        views=[];pose=object()
        def measured(required):
            self.assertEqual(required,('pick_carton',))
            return ['绿色纸箱'] if len(views)==1 else []
        node=SimpleNamespace(poses={'pick_carton':pose},
            look_at_pick_surface=lambda item,side:views.append(side),
            wait_for_pick_observations=measured)
        self.assertIs(CartonPick.observe_pick_item(node,'pick_carton'),pose)
        self.assertEqual(views,[1.,-1.])

    def test_initial_pick_uses_local_route_only_for_near_measured_workcell(self):
        calls=[]
        base=(np.zeros(3),Rotation.identity())
        node=SimpleNamespace(map_navigation=True,perception=object(),poses={BASE:base},
            approach_workcell=lambda **kwargs:calls.append(kwargs['nearby']),
            get_logger=lambda:SimpleNamespace(info=lambda _:None))
        CartonPick.approach_initial_pick(node)
        node.poses['workbench']=(np.array([2.8,0.,.4]),Rotation.identity())
        CartonPick.approach_initial_pick(node)
        node.poses['workbench']=(np.array([4.,0.,.4]),Rotation.identity())
        CartonPick.approach_initial_pick(node)
        node.perception=None
        node.poses['workbench']=(np.array([2.,0.,.4]),Rotation.identity())
        CartonPick.approach_initial_pick(node)
        self.assertEqual(calls,[False,True,False,False])

    def test_gazebo_server_and_window_use_separate_entries_and_owned_shutdown(self):
        from launch import LaunchContext
        spec=importlib.util.spec_from_file_location('split_pick_scene',ROOT/'pick_scene.launch.py')
        scene=importlib.util.module_from_spec(spec);spec.loader.exec_module(scene)
        context=LaunchContext()
        context.launch_configurations.update(world='husky_training',setup_path=str(ROOT/'clearpath'))
        actions=scene.start_gazebo(context)
        server=dict(actions[2].launch_arguments)
        window=dict(actions[3].actions[0].launch_arguments)
        server_args=shlex.split(server['gz_args']);window_args=shlex.split(window['gz_args'])
        gui_file=Path(window_args[window_args.index('--gui-config')+1])
        try:
            self.assertIn('-s',server_args);self.assertNotIn('-g',server_args)
            self.assertIn('-g',window_args);self.assertNotIn('-s',window_args)
            self.assertTrue(Path(server_args[0]).is_file())
            self.assertEqual(server['on_exit_shutdown'],'true')
            self.assertEqual(window['on_exit_shutdown'],'true')
            self.assertIn('<topic>/a200_0000/cmd_vel</topic>',gui_file.read_text())
        finally:
            gui_file.unlink(missing_ok=True)

    def test_close_camera_view_centres_measured_surface_with_mount_offset(self):
        calibration=ROOT/'clearpath/room_grasp_camera.urdf.xacro'
        origin=np.array([.38,-.12,.72])
        for target in ([.65,-.10,.30],[.75,.15,.35],[.60,.02,.28],[.766,.003,.510]):
            flange=camera_look_at_flange(calibration,origin,target)
            camera=compose(flange,wrist_camera_mount(calibration))
            np.testing.assert_allclose(camera[0],origin,atol=1e-12)
            optical_axis=camera[1].apply([1.,0.,0.])
            direction=np.asarray(target)-origin
            np.testing.assert_allclose(optical_axis,direction/np.linalg.norm(direction),atol=1e-12)

    def test_camera_view_rejects_invalid_or_coincident_target(self):
        calibration=ROOT/'clearpath/room_grasp_camera.urdf.xacro'
        for target in ([.27,.02,.68],[float('nan'),0.,0.]):
            with self.assertRaises(ValueError):
                camera_look_at_flange(calibration,[.27,.02,.68],target)

    def test_home_alignment_handoff_rejects_remote_or_moving_robot(self):
        origin=(np.zeros(3),Rotation.identity())
        close=(np.array([.10,0.,0.]),Rotation.from_euler('z',.2))
        self.assertTrue(home_alignment_ready(origin,close,(.01,.04)))
        self.assertFalse(home_alignment_ready(origin,close,(.08,.04)))
        self.assertFalse(home_alignment_ready(origin,close,(.01,.30)))
        self.assertFalse(home_alignment_ready(origin,(np.array([.4,0.,0.]),close[1]),(.01,.04)))

    def test_shared_control_wait_keeps_callbacks_on_the_same_executor(self):
        state=SimpleNamespace(count=0)
        def spin(**kwargs):state.count+=1
        node=SimpleNamespace(base_start=None,control_executor=SimpleNamespace(spin_once=spin))
        with patch('pick_carton.rclpy.ok',return_value=True),patch('pick_carton.rclpy.spin_once',side_effect=AssertionError('不应切回全局执行器')):
            CartonPick.wait_for(node,lambda:state.count>=3,2.,'未完成')
        self.assertEqual(state.count,3)

    def test_shared_control_cancellation_does_not_move_node_to_global_executor(self):
        future=object();received=[]
        node=SimpleNamespace(send_base_speed=lambda:None,base_start=None,picked=True,
            active_goal=SimpleNamespace(cancel_goal_async=lambda:future),target_removed=False,carton_attached=False,
            control_executor=SimpleNamespace(spin_until_future_complete=lambda f,**kwargs:received.append(f)))
        with patch('pick_carton.rclpy.spin_until_future_complete',side_effect=AssertionError('不应迁移节点')):
            CartonPick.stop(node)
        self.assertEqual(received,[future])

    def test_startup_navigation_progresses_while_arm_is_being_prepared(self):
        from action_msgs.msg import GoalStatus
        state=SimpleNamespace(time=0.,position=0.,requested=False)
        result=SimpleNamespace(done=lambda:state.time>=8.,result=lambda:SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        handle=SimpleNamespace(accepted=True,get_result_async=lambda:result)
        def send(goal,**kwargs):
            state.requested=True
            return SimpleNamespace(done=lambda:True,result=lambda:handle)
        node=SimpleNamespace(goal=None)
        def wait(condition,timeout):
            for _ in range(20):
                if condition():return True
                state.time+=1.;state.position+=.2
            return False
        node.wait_for=wait
        arm_distance=[]
        def prepare():
            self.assertTrue(state.requested)
            self.assertIs(node.goal,handle)
            self.assertFalse(result.done())
            self.assertTrue(wait(lambda:state.time>=4.,10.))
            arm_distance.append(state.position)
        self.assertTrue(RoomSearch.navigate(node,SimpleNamespace(send_goal_async=send),object(),
                                            '开局观察点',on_started=prepare))
        self.assertGreater(arm_distance[0],.5)
        self.assertIsNone(node.goal)

    def test_rejected_startup_navigation_does_not_begin_arm_preparation(self):
        calls=[]
        rejected=SimpleNamespace(accepted=False)
        request=SimpleNamespace(done=lambda:True,result=lambda:rejected)
        node=SimpleNamespace(wait_for=lambda condition,timeout:condition())
        nav=SimpleNamespace(send_goal_async=lambda *args,**kwargs:request)
        self.assertFalse(RoomSearch.navigate(node,nav,object(),'开局观察点',on_started=lambda:calls.append(True)))
        self.assertFalse(calls)

    def test_rgb_depth_arrival_reordering_keeps_timestamp_matched_visual_confirmation(self):
        import cv2
        vision=SimpleNamespace(cv2=cv2,bridge=SimpleNamespace(imgmsg_to_cv2=lambda msg,encoding:msg.array))
        feedback=GreenBlockFeedback(vision,ROOT/'clearpath/room_grasp_camera.urdf.xacro')
        feedback.reference=np.array([0.,0.,1.])
        feedback.intrinsics=np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]])
        feedback.camera_at=lambda stamp:(np.zeros(3),Rotation.identity())
        rgb=np.zeros((480,640,3),dtype=np.uint8);rgb[221:259,309:331]=[0,180,0]
        depth=np.full((480,640),np.inf,dtype=np.float32);depth[221:259,309:331]=1.045
        def frame(stamp,array):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nanosec=stamp)),array=array)
        feedback.on_image(frame(0,rgb),depth=False)
        feedback.on_image(frame(66_000_000,rgb),depth=False)
        feedback.on_image(frame(0,depth),depth=True)
        self.assertEqual(feedback.observation[0],1.)
        feedback.on_image(frame(133_000_000,rgb),depth=False)
        feedback.on_image(frame(66_000_000,depth),depth=True)
        self.assertEqual(feedback.previous[0],1.)
        self.assertAlmostEqual(feedback.observation[0],1.066)
        np.testing.assert_allclose(feedback.observation[1],[0.,0.,1.],atol=.005)

    def test_complete_lane_merge_fits_doorway_with_full_robot_footprint(self):
        import cv2,yaml
        saved=yaml.safe_load((ROOT/'maps/room_search/layout.yaml').read_text())
        image=cv2.imread(str(ROOT/'maps/room_search'/saved['image']),cv2.IMREAD_GRAYSCALE)
        data=np.where(np.flipud(image)<100,254,0).astype(np.uint8)
        origin=SimpleNamespace(position=SimpleNamespace(x=saved['origin'][0],y=saved['origin'][1]),
            orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.))
        costmap=SimpleNamespace(metadata=SimpleNamespace(resolution=saved['resolution'],
            size_x=data.shape[1],size_y=data.shape[0],origin=origin),data=data.ravel())
        entry=np.array([2.87,-.63,0.]);runout=np.array([4.02,-.63,0.])
        merge=lane_merge_poses(entry,0.)
        self.assertTrue(all(lane_corridor_free(costmap,p,p) for p in merge))
        self.assertTrue(lane_corridor_free(costmap,(entry,Rotation.identity()),(runout,Rotation.identity())))

    def test_direct_lane_checks_whole_robot_footprint_and_unknown_cells(self):
        pose=SimpleNamespace(position=SimpleNamespace(x=0.,y=0.),
                             orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.))
        meta=SimpleNamespace(resolution=.05,size_x=120,size_y=100,origin=pose)
        data=np.zeros((100,120),dtype=np.uint8)
        costmap=SimpleNamespace(metadata=meta,data=data.ravel())
        entry=np.array([2.,2.,0.]),Rotation.identity()
        end=np.array([4.,2.,0.]),Rotation.identity()
        self.assertTrue(lane_corridor_free(costmap,entry,end))
        data[46,60]=254  # 车身右/左边缘内，虽不在中心线上也必须拦截。
        self.assertFalse(lane_corridor_free(costmap,entry,end))
        data[46,60]=0;data[40,70]=255
        self.assertFalse(lane_corridor_free(costmap,entry,end))
        data[40,70]=0;data[70,70]=254
        self.assertTrue(lane_corridor_free(costmap,entry,end))

    def test_preparation_motion_keeps_grasp_locations_without_skipping_arm_deployment(self):
        speed=.04;deployment=18.;advance=.03;shift=advance/speed
        self.assertEqual(rebased_phase_time(0.,deployment,shift),0.)
        for stamp in (deployment,deployment+.75,deployment+2.3,deployment+7.8):
            new_time=rebased_phase_time(stamp,deployment,shift)
            self.assertAlmostEqual(advance+speed*new_time,speed*stamp)
        with self.assertRaises(RuntimeError):rebased_phase_time(1.,2.,2.1)

    def test_rolling_entry_rejects_near_but_misaligned_or_wrong_lane(self):
        base=(np.zeros(3),Rotation.identity())
        target=(np.array([1.2,.6,.575]),Rotation.identity())
        self.assertTrue(rolling_entry_geometry(base,target))
        self.assertFalse(rolling_entry_geometry((base[0],Rotation.from_euler('z',.20)),target))
        self.assertFalse(rolling_entry_geometry(base,(np.array([1.2,.3,.575]),target[1])))
        self.assertFalse(rolling_entry_geometry(base,(np.array([.7,.6,.575]),target[1])))
        yawed = (np.zeros(3), Rotation.from_euler('z', -.08))
        outside_lane = (yawed[1].apply([.99,.56,.575]), Rotation.identity())
        self.assertFalse(rolling_entry_geometry(yawed,outside_lane))
        world=(np.array([2.,-1.,0.]),Rotation.from_euler('z',.8))
        self.assertTrue(rolling_entry_geometry(world,compose(world,target)))

    def test_rolling_entry_preserves_a_recent_confirmed_target_through_a_visual_gap(self):
        heading = Rotation.identity()
        block = np.array([2., .60, .575]), heading
        state = SimpleNamespace(now=10.)
        ready = SimpleNamespace(server_is_ready=lambda: True, service_is_ready=lambda: True)
        node = SimpleNamespace(
            entry_visual_lock=None, block_feedback=SimpleNamespace(
                previous=(9.8, block[0].copy()), observation=(9.9, block[0].copy())),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(
                nanoseconds=int(state.now * 1e9))),
            base_feedback_ready=lambda: True, joint_state=object(),
            fresh_sim_feedback=lambda *_: True, joint_sim_time=10., joint_time=10.,
            base_forward_speed=.12, base_motion=(.12, .01),
            poses={BASE: (np.array([.6, 0., 0.]), heading)},
            nav_takeover=SimpleNamespace(service_is_ready=lambda: True),
            arm=ready, move_group=ready, ik_client=ready, cartesian_client=ready, gripper=ready)
        node.confirmed_block = lambda: MovingGrasp.confirmed_block(node)
        self.assertFalse(MovingGrasp.entry_ready(node, block))
        node.poses[BASE] = np.array([.92, 0., 0.]), heading
        state.now = 12.5
        self.assertTrue(MovingGrasp.entry_ready(node, block))
        self.assertFalse(MovingGrasp.entry_ready(node, (block[0] + [0., 0., .15], heading)))
        state.now = 13.5
        self.assertFalse(MovingGrasp.entry_ready(node, block))

    def test_navigation_to_nearfield_takeover_preserves_motion_and_gates_freshness(self):
        from geometry_msgs.msg import Twist
        fake,commands,states=self.handoff_sensor()
        motion=Twist();motion.linear.x=.12
        with patch('mapping_sensors.scan_allows_motion',return_value=True):
            MappingSensors.on_nav_cmd(fake,motion)
            count=len(commands)
            result=MappingSensors.release_to_nearfield(fake,SimpleNamespace(data=True),SimpleNamespace())
        self.assertTrue(result.success)
        self.assertFalse(fake.navigation_enabled)
        self.assertEqual(len(commands),count)
        self.assertAlmostEqual(commands[-1].linear.x,.12)
        MappingSensors.on_nav_cmd(fake,Twist())
        self.assertEqual(len(commands),count)
        fake,commands,states=self.handoff_sensor()
        fake.scan_ready=lambda:False
        result=MappingSensors.release_to_nearfield(fake,SimpleNamespace(data=True),SimpleNamespace())
        self.assertFalse(result.success)

    def test_scheduled_insertion_is_not_mistaken_for_tracking_error(self):
        aim=np.zeros(3);offset=np.array([0., .065, 0.])
        np.testing.assert_allclose(insertion_target(aim,offset,3.,3.,5.),offset)
        np.testing.assert_allclose(insertion_target(aim,offset,4.,3.,5.),offset/2)
        np.testing.assert_allclose(insertion_target(aim,offset,6.,3.,5.),aim)
        actual=offset+[.03,0.,0.]
        self.assertGreater(np.linalg.norm(actual-insertion_target(aim,offset,3.,3.,5.)),.025)

    def handoff_sensor(self):
        commands=[];states=[]
        fake=SimpleNamespace(navigation_enabled=False,nav_moving=False,nav_handoff_deadline=None,
            nav_output=SimpleNamespace(publish=lambda m:commands.append(m)),
            nav_handoff_state=SimpleNamespace(publish=lambda m:states.append(m.data)),
            odom_ready=lambda:True,scan_ready=lambda:True,nav_points=np.empty((0,2)),
            get_logger=lambda:SimpleNamespace(warning=lambda *args,**kwargs:None))
        fake.set_navigation_enabled=lambda req,res:MappingSensors.set_navigation_enabled(fake,req,res)
        result=MappingSensors.begin_rolling_handoff(fake,SimpleNamespace(data=True),SimpleNamespace())
        self.assertTrue(result.success)
        return fake,commands,states

    def test_rolling_handoff_waits_for_valid_motion_without_publishing_an_idle_stop(self):
        from geometry_msgs.msg import Twist
        fake,commands,states=self.handoff_sensor()
        MappingSensors.on_nav_cmd(fake,Twist())
        self.assertFalse(commands)
        slow=Twist();slow.linear.x=-.006
        with patch('mapping_sensors.scan_allows_motion',return_value=True):
            MappingSensors.on_nav_cmd(fake,slow)
        self.assertFalse(commands)
        motion=Twist();motion.linear.x=-.03
        with patch('mapping_sensors.scan_allows_motion',return_value=True):
            MappingSensors.on_nav_cmd(fake,motion)
        self.assertEqual(states,['waiting','active'])
        self.assertAlmostEqual(commands[-1].linear.x,-.03)

    def test_rolling_handoff_obstacle_and_timeout_still_stop_the_robot(self):
        from geometry_msgs.msg import Twist
        fake,commands,states=self.handoff_sensor()
        motion=Twist();motion.linear.x=-.03
        with patch('mapping_sensors.scan_allows_motion',return_value=False):
            MappingSensors.on_nav_cmd(fake,motion)
        self.assertEqual(states[-1],'blocked')
        self.assertEqual(commands[-1].linear.x,0.)
        fake,commands,states=self.handoff_sensor()
        fake.nav_handoff_deadline=time.monotonic()-1.
        MappingSensors.stop_on_stale(fake)
        self.assertEqual(states[-1],'timeout')
        self.assertFalse(fake.navigation_enabled)
        self.assertEqual(commands[-1].linear.x,0.)
        fake,commands,states=self.handoff_sensor()
        fake.scan_ready=lambda:False
        MappingSensors.stop_on_stale(fake)
        self.assertEqual(states[-1],'blocked')
        self.assertFalse(fake.navigation_enabled)
        self.assertEqual(commands[-1].linear.x,0.)

    def test_reverse_envelope_contains_rotated_stand_along_whole_retreat(self):
        from itertools import product
        stand = np.array([.1, .62, .13]), Rotation.from_euler('z', .13)
        dimensions, envelope = reverse_stand_envelope(stand, 2.)
        corners = np.array(list(product(*[(-size/2, size/2) for size in (.56, .56, .53)])))
        for distance in np.linspace(0., 2., 7):
            for lateral in (-.020, .020):
                for yaw in (-.015, .015):
                    points = stand[0]+stand[1].apply(corners)+[distance, -lateral, 0.]
                    points = Rotation.from_euler('z', -yaw).apply(points)
                    self.assertTrue(np.all(np.abs(points-envelope[0]) <= dimensions/2+1e-9))

    def test_stow_arrival_tracks_base_frame_while_robot_keeps_moving(self):
        identity = Rotation.identity()
        base = (np.zeros(3), identity)
        target = (np.array([.4, .0, .6]), Rotation.from_euler('y', .4))
        fake = SimpleNamespace(poses={BASE:base, 'arm_0_end_effector_link':compose(base, target)})
        clock = SimpleNamespace(seconds=0.)
        fake.get_clock = lambda: SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=int(clock.seconds*1e9)))
        commanded=[]
        fake.move_straight=lambda pose, *args, **kwargs:commanded.append(pose)
        def wait_for(condition, *args, **kwargs):
            for _ in range(20):
                clock.seconds+=.05
                current=(np.array([-.03*clock.seconds,0.,0.]),identity)
                fake.poses={BASE:current,'arm_0_end_effector_link':compose(current,target)}
                if condition():return
            self.fail('移动底盘上的收臂到位检查未能通过')
        fake.wait_for=wait_for
        MovingGrasp.move_carton_relative(fake,target,'收臂',lambda:None)
        self.assertGreaterEqual(clock.seconds,.20)
        np.testing.assert_allclose(commanded[0][0],target[0])

    def test_old_separate_contacts_do_not_count_as_current_two_pad_grip(self):
        fake=SimpleNamespace(
            pad_contacts={GRIP_PADS[0]:(10.,1.),GRIP_PADS[1]:(10.3,1.35)},
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1_400_000_000)))
        self.assertFalse(MovingGrasp.touching_both_pads(fake,9.9))
        fake.pad_contacts[GRIP_PADS[0]]=(10.4,1.4)
        self.assertTrue(MovingGrasp.touching_both_pads(fake,9.9))

    def test_integral_removes_persistent_actuator_offset_without_unbounded_windup(self):
        forward=np.array([1.,0.,0.]);bias=np.zeros(3);actual=.008
        errors=[]
        for _ in range(150):
            bias=longitudinal_integral(bias,np.array([-actual,0.,0.]),forward,.02)
            command=-.8*actual+bias[0]
            actual+=.2*((command+.008)-actual)
            errors.append(abs(actual))
        self.assertLess(errors[-1],.001)
        for _ in range(1000):bias=longitudinal_integral(bias,[-1.,0.,0.],forward,.02)
        self.assertLessEqual(np.linalg.norm(bias),.0200001)

    def test_partial_top_must_not_move_target_toward_visible_half(self):
        x,y=np.meshgrid(np.linspace(-.023,.023,40),np.linspace(-.040,.040,60))
        top=np.c_[x.ravel(),y.ravel(),np.full(x.size,.620)]
        center=green_top_center(top)
        np.testing.assert_allclose(center,[0,0,.575],atol=1e-6)
        self.assertIsNone(green_top_center(top[top[:,0]>0]))
        self.assertIsNone(green_top_center(top[top[:,1]>0]))

    def test_visible_side_does_not_bias_block_height_downward(self):
        x,y=np.meshgrid(np.linspace(-.023,.023,40),np.linspace(-.040,.040,60))
        top=np.c_[x.ravel(),y.ravel(),np.full(x.size,.620)]
        y,z=np.meshgrid(np.linspace(-.040,.040,60),np.linspace(.601,.619,50))
        side=np.c_[np.full(y.size,.023),y.ravel(),z.ravel()]
        center=green_top_center(np.vstack([top,side]))
        self.assertIsNotNone(center)
        self.assertAlmostEqual(center[2],.575,places=5)

    def test_wrist_projection_uses_pose_at_image_time_and_rejects_stale_joints(self):
        identity = Rotation.identity()
        base = (np.array([2., 1., 0.]), Rotation.from_euler('z', .4))
        history = deque([(1., (np.array([.4, .2, .6]), identity)),
                         (2., (np.array([.1, .7, .5]), Rotation.from_euler('y', .5)))])
        vision = SimpleNamespace(odom_at=lambda stamp: base)
        feedback = GreenBlockFeedback(vision, ROOT/'clearpath/room_grasp_camera.urdf.xacro',
                                     sensor_name='room_wrist_rgbd', flange_history=history)
        observed = feedback.camera_at(1.02)
        expected = compose(compose(base, history[0][1]), feedback.camera)
        np.testing.assert_allclose(observed[0], expected[0])
        self.assertLess((observed[1].inv()*expected[1]).magnitude(), 1e-9)
        self.assertIsNone(feedback.camera_at(1.3))
        vision.odom_at = lambda stamp: None
        self.assertIsNone(feedback.camera_at(1.02))

    def test_world_target_remains_fixed_while_base_moves(self):
        robot = simulation_robot(ROOT/'clearpath')
        chain = JointChain(robot, 'arm_0_end_effector_link')
        seed = np.array(APPROACH_SEED)
        base = (np.array([2., 1., 0.]), Rotation.from_euler('z', .4))
        forward = base[1].apply([1., 0., 0.])
        current = compose(base, chain.pose(dict(zip(ARM_JOINTS, seed))))
        dummy = SimpleNamespace(poses={BASE: base, 'arm_0_end_effector_link':current}, base_forward_speed=.055,
                                perception=SimpleNamespace(flange=chain))
        dummy.corrected_joints = lambda *args: MovingGrasp.corrected_joints(dummy, *args)
        target = compose(base, chain.pose(dict(zip(ARM_JOINTS, seed))))[0]
        for horizon in [.035, .13, .24]:
            joints = MovingGrasp.world_servo_joints(dummy, ARM_JOINTS, seed, target, horizon, forward)
            predicted = (base[0]+forward*.055*horizon, base[1])
            actual = compose(predicted, chain.pose(dict(zip(ARM_JOINTS,joints))))[0]
            self.assertLess(np.linalg.norm(actual-target), .0025)

    def test_only_image_time_joint_pose_can_transform_single_camera(self):
        from sensor_msgs.msg import JointState
        robot=simulation_robot(ROOT/'clearpath')
        poses=WristCameraPoses(robot)
        self.assertIsNone(poses.at(1.0))
        first=JointState(name=list(ARM_JOINTS),position=list(APPROACH_SEED))
        first.header.stamp.sec=1
        poses.on_joints(first)
        original=poses.at(1.02)
        second=JointState(name=list(ARM_JOINTS),position=list(APPROACH_SEED))
        second.position[0]+=.8
        second.header.stamp.sec=2
        poses.on_joints(second)
        np.testing.assert_allclose(poses.at(1.02)[0],original[0])
        self.assertGreater(np.linalg.norm(poses.at(2.)[0]-original[0]),.05)
        self.assertIsNone(poses.at(1.5))

    def test_base_joint_camera_turn_preserves_height_and_changes_heading(self):
        robot=simulation_robot(ROOT/'clearpath')
        chain=JointChain(robot,'training_rgbd_optical')
        angles=dict(zip(ARM_JOINTS,APPROACH_SEED))
        first=chain.pose(angles)
        angles[ARM_JOINTS[0]]+=.55
        second=chain.pose(angles)
        self.assertAlmostEqual(first[0][2],second[0][2],places=8)
        change=(second[1]*first[1].inv()).as_rotvec()
        np.testing.assert_allclose(change,[0,0,.55],atol=1e-6)

    def test_marker_and_grasp_use_same_optical_origin(self):
        from sensor_msgs.msg import JointState
        robot=simulation_robot(ROOT/'clearpath')
        state=JointState(name=list(ARM_JOINTS),position=list(APPROACH_SEED))
        state.header.stamp.sec=1
        camera=WristCameraPoses(robot);camera.on_joints(state)
        flange=JointChain(robot,'arm_0_end_effector_link').pose(dict(zip(state.name,state.position)))
        identity=(np.zeros(3),Rotation.identity())
        feedback=GreenBlockFeedback(SimpleNamespace(odom_at=lambda _:identity),
            ROOT/'clearpath/room_grasp_camera.urdf.xacro',flange_history=deque([(1.,flange)]))
        first=camera.at(1.);second=feedback.camera_at(1.)
        np.testing.assert_allclose(first[0],second[0],atol=1e-9)
        self.assertLess((first[1].inv()*second[1]).magnitude(),1e-9)

    def test_gazebo_and_moveit_contain_real_camera_collisions(self):
        spec = importlib.util.spec_from_file_location('pick_launch', ROOT/'pick_moveit.launch.py')
        launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launch)
        with TemporaryDirectory() as directory:
            setup=Path(directory)/'clearpath';copytree(ROOT/'clearpath', setup)
            for robot in [simulation_robot(setup), ET.fromstring(launch.planning_description(setup,'a200_0000'))]:
                for name in ['room_wrist_camera','room_camera_bracket']:
                    self.assertIsNotNone(robot.find(f"link[@name='{name}']/collision"),name)
                cameras=[c for c in robot.findall('.//sensor') if c.get('type')=='rgbd_camera']
                self.assertEqual(len(cameras),1)
                self.assertEqual(cameras[0].findtext('topic'),'/husky_training/rgbd')
                self.assertIsNone(robot.find("link[@name='training_rgbd_link']"))
                mesh=robot.find("link[@name='room_wrist_camera']/visual/geometry/mesh")
                self.assertTrue(Path(mesh.get('filename').removeprefix('file://')).is_file())
                self.assertIsNone(robot.find("link[@name='training_camera_bracket']"))
                self.assertIsNone(robot.find("joint[@name='training_camera_bracket_mount']"))
                joint=robot.find("joint[@name='room_wrist_camera_mount']")
                self.assertEqual(joint.find('parent').get('link'),'arm_0_end_effector_link')


if __name__=='__main__':
    unittest.main()
