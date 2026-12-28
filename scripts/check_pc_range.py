#!/usr/bin/env python3
"""Print statistics for one cloud, then exit (ROS2)."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from pointcloud_utils import xyz_array, run_node


class CheckRange(Node):
    def __init__(self):
        super().__init__('check_pc_range')
        topic = self.declare_parameter('topic', '/camera3D/point_cloud').value
        self.sub = self.create_subscription(PointCloud2, topic, self.callback, qos_profile_sensor_data)

    def callback(self, msg):
        points = xyz_array(msg).reshape(-1, 3)
        finite = np.isfinite(points).all(axis=1)
        zero = (np.abs(points) < 1e-9).all(axis=1)
        valid = points[finite & ~zero]
        print(f'frame={msg.header.frame_id}, shape={msg.width}x{msg.height}')
        print(f'total={len(points)}, nonfinite={int((~finite).sum())}, zero={int(zero.sum())}, valid={len(valid)}')
        if len(valid):
            print('XYZ min:', valid.min(axis=0), 'max:', valid.max(axis=0))
            print('Z p10/median/p90:', np.percentile(valid[:, 2], [10, 50, 90]))
        rclpy.shutdown()


if __name__ == '__main__':
    run_node(CheckRange)
