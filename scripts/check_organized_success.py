#!/usr/bin/env python3
"""Compare corresponding frames by timestamp; never compare unrelated bag frames."""
from collections import OrderedDict
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from pointcloud_utils import xyz_array, run_node


class CheckOrganized(Node):
    def __init__(self):
        super().__init__('check_organized_success')
        self.width = self.declare_parameter('original_width', 800).value
        self.height = self.declare_parameter('original_height', 600).value
        self.pending = [OrderedDict(), OrderedDict()]
        self.done = False
        self.subs = []
        for index, (name, default) in enumerate([
            ('input_topic', '/camera3D/point_cloud_meters'),
            ('output_topic', '/camera/depth/color/points'),
        ]):
            topic = self.declare_parameter(name, default).value
            self.subs.append(self.create_subscription(PointCloud2, topic,
                lambda msg, i=index: self.callback(i, msg), qos_profile_sensor_data))

    def callback(self, side, msg):
        if self.done:
            return
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id)
        self.pending[side][key] = msg
        if len(self.pending[side]) > 10:
            self.pending[side].popitem(last=False)
        if key not in self.pending[1-side]:
            return
        raw, organized = (cache.pop(key) for cache in self.pending)
        ok_meta = (organized.width == self.width and organized.height == self.height
                   and organized.point_step == 12 and organized.row_step == self.width * 12)
        a, b = xyz_array(raw).reshape(-1, 3), xyz_array(organized).reshape(-1, 3)
        ok_points = a.shape == b.shape and np.allclose(a, b, equal_nan=True, rtol=0, atol=0)
        print(f'matching frame={key}, metadata OK={ok_meta}, all XYZ pixels unchanged={ok_points}')
        self.done = True
        if not (ok_meta and ok_points):
            raise RuntimeError('Organized cloud verification failed')
        rclpy.shutdown()


if __name__ == '__main__':
    run_node(CheckOrganized)
