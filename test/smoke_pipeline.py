#!/usr/bin/env python3
"""Run real ROS2 processes on a private domain and exercise the full pipeline."""
import os
os.environ.setdefault('ROS_DOMAIN_ID', '87')
os.environ.setdefault('ROS_LOG_DIR', '/tmp/pallet_ros2_smoke_logs')
from array import array
import argparse
import signal
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.srv import SetParametersAtomically, GetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from geometry_msgs.msg import PoseArray, PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Header
from ament_index_python.packages import get_package_share_directory
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_utils import xyz_cloud, xyz_array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real-profile', action='store_true')
    parser.add_argument('--scepter', action='store_true', help='Publish live flat XYZRGB in metres without /clock')
    parser.add_argument('--m120', action='store_true', help='Test metric front faces with external Scepter input')
    args = parser.parse_args()
    if args.m120:
        args.scepter = True

    if args.scepter:
        launch = ['scepter_live.launch.py', 'source:=external',
                  'profile:=' + ('m120' if args.m120 else 'real' if args.real_profile else 'standard')]
        raw_topic, frame_id = '/Scepter/depth/points', 'Scepter_points_frame'
    else:
        launch = ['detection_pipeline.launch.py', 'opencv_show:=false', 'use_sim_time:=true',
                  'use_simulation:=' + ('false' if args.real_profile else 'true')]
        raw_topic, frame_id = '/camera3D/point_cloud', 'depth_camera_frame'
    log_path = Path('/tmp/pallet_ros2_smoke_real.log' if args.real_profile else '/tmp/pallet_ros2_smoke.log')
    if args.m120:
        log_path = Path('/tmp/pallet_smoke_m120.log')
    with log_path.open('w') as log:
        process = subprocess.Popen(['ros2', 'launch', 'multi_pallet_detection', *launch],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        node = None
        try:
            rclpy.init()
            node = Node('pipeline_smoke_test')
            received = {}
            topic_errors = []

            def receive(topic, message):
                received[topic] = message
                if topic == '/pd_front_edge_pointcloud':
                    fields = {field.name for field in message.fields}
                    if not ({'x', 'y', 'z'} <= fields and 'rgb' not in fields and
                            message.width * message.height <= 800):
                        topic_errors.append('Front-edge topic must contain per-column XYZ points')
                elif topic == '/pd_pallet_rgb_pointcloud':
                    fields = {field.name for field in message.fields}
                    if 'rgb' not in fields or message.height <= 1:
                        topic_errors.append('Segmentation topic received unorganized/non-RGB points')

            subscriptions = []
            for topic, typ in [('/camera3D/point_cloud_meters', PointCloud2),
                               ('/camera/depth/color/points', PointCloud2),
                               ('/pd_filtered_pointcloud', PointCloud2),
                               ('/pd_ground_filtered_pointcloud', PointCloud2),
                               ('/pd_front_edge_pointcloud', PointCloud2),
                               ('/pd_pallet_rgb_pointcloud', PointCloud2),
                               ('/pd_pallet_front', PoseArray),
                               ('/pd_pallet_front_pose', PoseStamped),
                               ('/pd_pallet_pose', PoseStamped),
                               ('/pd_pallet_pose_kalman', PoseWithCovarianceStamped)]:
                subscriptions.append(node.create_subscription(typ, topic,
                    lambda message, t=topic: receive(t, message), qos_profile_sensor_data))
            # Best-effort input verifies sensor QoS interoperability.
            publisher = node.create_publisher(PointCloud2, raw_topic, qos_profile_sensor_data)
            clock = None if args.scepter else node.create_publisher(Clock, '/clock', 1)
            setter = node.create_client(SetParametersAtomically, '/pallet_detection/set_parameters_atomically')
            getter = node.create_client(GetParameters, '/pallet_detection/get_parameters')

            def wait_for(predicate, seconds=20):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    assert process.poll() is None, log_path.read_text()[-5000:]
                    rclpy.spin_once(node, timeout_sec=0.1)
                    if predicate():
                        return
                raise AssertionError(f'Timed out. Received {list(received)}. Logs: {log_path.read_text()[-5000:]}')

            wait_for(lambda: setter.service_is_ready() and getter.service_is_ready()
                     and publisher.get_subscription_count() > 0)

            def set_parameters(values, expected=True):
                req = SetParametersAtomically.Request(parameters=[
                    Parameter(name, value=value).to_parameter_msg() for name, value in values.items()])
                future = setter.call_async(req)
                wait_for(future.done)
                assert future.result().result.successful == expected, future.result()

            future = getter.call_async(GetParameters.Request(names=['min_x_cutoff','min_cluster_size','use_sim_time']))
            wait_for(future.done)
            values = future.result().values
            assert values[0].double_value == (-1.2 if args.real_profile or args.m120 else -1.05)
            assert values[1].integer_value == (1000 if args.m120 else 1200 if args.real_profile else 300)
            assert values[2].bool_value == (not args.scepter)
            set_parameters({'downsample_scale': 0}, expected=False)
            set_parameters({'min_x_cutoff': 9.0}, expected=False)
            set_parameters({'min_scale': 8.0, 'max_scale': 7.0}, expected=False)
            set_parameters({'k_search': 380.0}, expected=False)
            print('PASS: startup profiles, simulation clock parameter, atomic parameter validation', flush=True)
            discovery_deadline = time.monotonic() + 2.0
            while time.monotonic() < discovery_deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            sequence = 0

            def publish_frame(points, expected_topic, repeat=1):
                nonlocal sequence
                sequence += 1
                header = Header(frame_id=frame_id)
                header.stamp.sec, header.stamp.nanosec = 100 + sequence, 123456789
                msg = xyz_cloud(points.reshape(-1, 3), header)
                if args.scepter:
                    padded = np.zeros((msg.width, 8), dtype='<f4')
                    padded[:, :3] = points.reshape(-1, 3) * 0.001
                    msg.fields.append(PointField(name='rgb', offset=16, datatype=PointField.FLOAT32, count=1))
                    msg.point_step, msg.row_step = 32, msg.width * 32
                    msg.data = array('B', padded.tobytes())
                for _ in range(repeat):
                    if clock is not None:
                        clock.publish(Clock(clock=header.stamp))
                    publisher.publish(msg)
                    time.sleep(0.1)
                wait_for(lambda: expected_topic in received and received[expected_topic].header.stamp == header.stamp, 40)
                return header

            zeros = np.zeros((600, 800, 3), dtype=np.float32)
            zeros[0, 0] = np.nan
            header = publish_frame(zeros, '/pd_ground_filtered_pointcloud', repeat=3)
            organized = received['/camera/depth/color/points']
            assert organized.header == header and (organized.width, organized.height) == (800, 600)
            np.testing.assert_equal(xyz_array(organized), zeros*0.001)
            assert received['/pd_filtered_pointcloud'].header == header
            for topic in ('/pd_filtered_pointcloud', '/pd_ground_filtered_pointcloud'):
                assert np.isnan(xyz_array(received[topic])).all(), topic
            print('PASS: 480000 points, NaN/zero preservation, exact stamp/frame, no-target path', flush=True)

            if args.m120:
                front = '/pd_pallet_front'
                pose_topic = '/pd_pallet_front_pose'
                rgb = '/pd_pallet_rgb_pointcloud'
                wait_for(lambda: front in received and received[front].header == header)
                assert not received[front].poses
                set_parameters({'active_segment': True}, expected=False)
                set_parameters({'thres': 1.1}, expected=False)
                # Optical ray grid with a horizontal floor and a vertical front.
                v, u = np.indices((600, 800))
                rx, ry = (u-400)/420., (v-300)/420.
                floor_z = 0.27 / np.maximum(ry, 0.001)
                for angle in (0, 10, -10):
                    a = np.deg2rad(angle)
                    z = 1.2 / (1.0 + np.tan(a)*rx)
                    x, y = np.abs(rx*z/np.cos(a)), ry*z
                    solid = (x<0.6) & (y>=0.13) & (y<0.27) & ((y<0.16) | (x<0.1) | (x>0.4))
                    depth = np.where(solid, z, np.where(floor_z<=1.7, floor_z, np.nan))
                    pts = (np.stack([rx*depth, ry*depth, depth], axis=2)*1000).astype(np.float32)
                    header = publish_frame(pts, front)
                    assert len(received[front].poses) == 1
                    wait_for(lambda: all(t in received and received[t].header == header for t in (pose_topic, rgb)))
                    pose = received[pose_topic].pose
                    assert pose == received[front].poses[0]
                    assert np.isfinite(xyz_array(received[rgb])[...,2]).sum() > 250
                    assert abs(pose.position.x)<0.025 and abs(pose.position.y-0.20)<0.025
                    assert abs(pose.position.z-1.2)<0.02
                    q = pose.orientation
                    measured = np.arctan2(2*(q.x*q.z + q.y*q.w), 1-2*(q.x*q.x + q.y*q.y))
                    assert abs(measured-a) < np.deg2rad(1)
                header = publish_frame(zeros, front)
                assert not received[front].poses and received[pose_topic].header != header
                wait_for(lambda: received[rgb].header == header)
                assert np.isnan(xyz_array(received[rgb])).all()
                assert not topic_errors and '/pd_pallet_pose' not in received
                print('PASS: M120 floor, segmentation, signed angles, pose stamps and empty on loss', flush=True)
                return

            # Deliberately bad frame must be dropped, without killing subsequent processing.
            malformed = xyz_cloud(zeros.reshape(-1, 3)[:10], Header(frame_id=frame_id))
            publisher.publish(malformed)
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.1)
            publish_frame(zeros, '/pd_ground_filtered_pointcloud')
            print('PASS: point count mismatch rejected; pipeline recovers', flush=True)

            # Build a pallet-shaped planar patch and a larger background plane.
            template = cv2.imread(str(Path(get_package_share_directory('multi_pallet_detection')) /
                                      'template/pallet1cell1cm.png'), cv2.IMREAD_GRAYSCALE)
            patch = cv2.resize(template, (300, 39)) > 2
            mask = np.zeros((600, 800), dtype=bool)
            mask[280:319, 250:550] = patch
            u, v = np.meshgrid(np.arange(800), np.arange(600))
            points = np.stack(((u-400)/300.0, 0.25 + v*0.0005,
                               np.where(mask, 2.0, 3.0)), axis=-1).astype(np.float32)*1000
            if not args.real_profile:
                header = publish_frame(points, '/pd_pallet_pose')
                wait_for(lambda: '/pd_pallet_pose_kalman' in received)
                assert received['/pd_pallet_pose'].header == header
                wait_for(lambda: all(topic in received and received[topic].header == header
                         for topic in ('/pd_front_edge_pointcloud', '/pd_pallet_rgb_pointcloud')))
                assert not topic_errors, topic_errors
                set_parameters({'min_cluster_size': 100000})
                missed_header = publish_frame(points, '/pd_front_edge_pointcloud')
                barrier = getter.call_async(GetParameters.Request(names=['active_segment']))
                wait_for(barrier.done)
                until = time.monotonic() + 0.5
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=0.05)
                assert received['/pd_pallet_rgb_pointcloud'].header.stamp != missed_header.stamp
                set_parameters({'min_cluster_size': 300})
                print('PASS: separate front-edge/segmentation topics; failed segmentation does not republish stale points', flush=True)
                print('PASS: original default parameters, ground removal, normals, segmentation and template matching produce pose', flush=True)

            # Also cover manual template scale and the non-segmentation branch.
            set_parameters({'active_remove_floor': False, 'active_segment': False,
                            'downsample_scale': 1, 'min_y_cutoff': 0.0, 'max_y_cutoff': 1.0,
                            'min_z_cutoff': 0.5, 'max_z_cutoff': 3.5,
                            'manual_scale': True, 'scale_par': 3.0, 'thres': 0.5})
            points[~mask] = np.nan
            header = publish_frame(points, '/pd_pallet_pose')
            wait_for(lambda: '/pd_pallet_pose_kalman' in received and
                     received['/pd_pallet_pose_kalman'].header.stamp == header.stamp)
            pose = received['/pd_pallet_pose']
            filtered = received['/pd_pallet_pose_kalman']
            assert pose.header == header and filtered.header == header
            assert np.isfinite([pose.pose.position.x, pose.pose.position.y, pose.pose.position.z,
                                filtered.pose.pose.orientation.w]).all()
            q = pose.pose.orientation
            assert abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1.0) < 1e-6
            assert abs(pose.pose.position.z-2.5) < 1e-5  # Preserves original 0.5 m offset.
            wait_for(lambda: '/pd_front_edge_pointcloud' in received and
                     received['/pd_front_edge_pointcloud'].header == header)
            assert ('/pd_pallet_rgb_pointcloud' not in received or
                    received['/pd_pallet_rgb_pointcloud'].header.stamp != header.stamp)
            assert not topic_errors, topic_errors
            print('PASS: manual scale, no segmentation, raw/Kalman pose, normalized orientation and preserved depth offset', flush=True)
            set_parameters({'thres': 2.0})
            header = publish_frame(points, '/pd_pallet_pose_kalman')
            assert received['/pd_pallet_pose'].header.stamp != header.stamp
            assert received['/pd_pallet_pose_kalman'].header == header
            set_parameters({'thres': 0.5})
            publish_frame(points, '/pd_pallet_pose')
            print('PASS: a missed match predicts with the current timestamp; subsequent detection recovers', flush=True)
            print(f'ALL PASSED. Process logs: {log_path}', flush=True)
        finally:
            if node:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)


if __name__ == '__main__':
    main()
