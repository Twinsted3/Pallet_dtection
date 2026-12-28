#!/usr/bin/env python3
"""Convert XYZ millimetres to metres without deleting pixels (including NaNs)."""
import math
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import PointCloud2
from pointcloud_utils import xyz_array, xyz_cloud, run_node


class PointCloudUnitConverter(Node):
    def __init__(self):
        super().__init__('pointcloud_unit_converter')
        readonly = ParameterDescriptor(read_only=True)
        input_topic = self.declare_parameter('input', '/camera3D/point_cloud', readonly).value
        output_topic = self.declare_parameter('output', '/camera3D/point_cloud_meters', readonly).value
        self.scale = self.declare_parameter('scale', 0.001, readonly).value
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('scale must be positive and finite')
        self.pub = self.create_publisher(PointCloud2, output_topic, 1)
        self.sub = self.create_subscription(PointCloud2, input_topic, self.callback, qos_profile_sensor_data)
        self.get_logger().info(f'Unit conversion: {input_topic} -> {output_topic}, scale={self.scale}')

    def callback(self, msg):
        try:
            self.pub.publish(xyz_cloud(xyz_array(msg) * self.scale, msg.header))
        except (ValueError, TypeError, OverflowError) as exc:
            self.get_logger().error(f'Invalid point cloud: {exc}', throttle_duration_sec=5.0)


if __name__ == '__main__':
    run_node(PointCloudUnitConverter)
