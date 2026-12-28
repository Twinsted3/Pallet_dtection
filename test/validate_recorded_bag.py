"""Validate the example recording or a ROS 2 bag directory supplied on the command line."""
import os
os.environ.setdefault('ROS_DOMAIN_ID','91')
os.environ.setdefault('ROS_LOG_DIR','/tmp/pallet_real_bag_logs')
import json, signal, subprocess, time, sys
from pathlib import Path
from collections import Counter, OrderedDict
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rosgraph_msgs.msg import Clock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_utils import xyz_array

bag = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
       Path(__file__).resolve().parents[2] / 'bags' / '2025-12-25-17-33-35_ros2')
metadata = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
source_frames = next(t['message_count'] for t in metadata['topics_with_message_count']
                     if t['topic_metadata']['name'] == '/camera3D/point_cloud')
rate = 0.5
duration = metadata['duration']['nanoseconds'] / 1e9

stats=Counter(); poses=[]; matching=0; raw_cache=OrderedDict(); errors=[]; stamps=set()
processes=[]; logs=[]
node=None

def callback(topic, msg):
    global matching
    stats[topic]+=1
    if topic=='/clock':
        return
    key=(msg.header.stamp.sec,msg.header.stamp.nanosec)
    if msg.header.frame_id != 'depth_camera_frame':
        errors.append(f'bad frame: {topic} {msg.header.frame_id}')
    if topic=='/camera3D/point_cloud':
        stamps.add(key)
        raw_cache[key]=msg
        if len(raw_cache)>8:raw_cache.popitem(last=False)
    if topic=='/camera/depth/color/points':
        if (msg.width,msg.height)!=(800,600):errors.append('bad organized shape')
        if matching<5 and key in raw_cache:
            np.testing.assert_allclose(xyz_array(msg).reshape(-1,3),
                xyz_array(raw_cache[key]).reshape(-1,3)*0.001,rtol=0,atol=0,equal_nan=True)
            matching+=1
    if topic=='/pd_pallet_pose':
        p,q=msg.pose.position,msg.pose.orientation
        values=[p.x,p.y,p.z,q.x,q.y,q.z,q.w]
        if not np.isfinite(values).all():errors.append('nonfinite pose')
        if abs(sum(x*x for x in values[3:])-1)>1e-5:errors.append('nonunit quaternion')
        if key not in stamps:errors.append('pose timestamp not from raw input')
        poses.append(values)

try:
    rclpy.init()
    node=Node('real_bag_validation')
    subs=[]
    for topic,typ in [('/clock',Clock),('/camera3D/point_cloud',PointCloud2),
        ('/camera3D/point_cloud_meters',PointCloud2),('/camera/depth/color/points',PointCloud2),
        ('/pd_filtered_pointcloud',PointCloud2),('/pd_ground_filtered_pointcloud',PointCloud2),
        ('/pd_pallet_rgb_pointcloud',PointCloud2),('/pd_pallet_pose',PoseStamped),
        ('/pd_pallet_pose_kalman',PoseWithCovarianceStamped)]:
        subs.append(node.create_subscription(typ,topic,lambda msg,t=topic:callback(t,msg),qos_profile_sensor_data))
    def start(cmd,path):
        log=open(path,'w');logs.append(log)
        process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(process)
        return process
    pipeline=start(['ros2','launch','multi_pallet_detection','detection_pipeline.launch.py',
                    'opencv_show:=false','use_sim_time:=true'],'/tmp/pallet_real_pipeline.log')
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.1)
        if node.count_publishers('/pd_filtered_pointcloud') and node.count_subscribers('/camera3D/point_cloud') >= 2:
            break
    else:raise RuntimeError('Pipeline startup timeout')
    time.sleep(2)
    player=start(['ros2','bag','play',str(bag),'--rate',str(rate),'--clock',
                  '--read-ahead-queue-size','10','--disable-keyboard-controls'], '/tmp/pallet_real_player.log')
    deadline=time.monotonic()+duration/rate+45
    while player.poll() is None and time.monotonic()<deadline:
        assert pipeline.poll() is None, 'Pipeline exited'
        rclpy.spin_once(node,timeout_sec=.1)
    assert player.poll()==0, 'Playback did not finish successfully'
    deadline=time.monotonic()+6
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.1)
    assert matching==5, f'Only {matching} paired raw/organized frames'
    assert len(poses)>0, 'No detected pose from real bag'
    assert stats['/pd_pallet_pose_kalman']>0
    assert not errors, errors
    results={'counts':dict(stats),'exact_raw_to_organized_comparisons':matching,
             'pose_xyz_min':np.array(poses)[:,:3].min(axis=0).tolist(),
             'pose_xyz_max':np.array(poses)[:,:3].max(axis=0).tolist(),
             'errors':errors,'source_pointcloud_frames':source_frames}
    Path('/tmp/pallet_real_validation.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2),flush=True)
finally:
    for process in reversed(processes):
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=5)
    for log in logs:log.close()
    if node:node.destroy_node()
    if rclpy.ok():rclpy.shutdown()
