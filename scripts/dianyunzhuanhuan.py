#!/usr/bin/env python3
"""Restore organized dimensions; source must retain original row-major pixels."""
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import PointCloud2
from pointcloud_utils import xyz_array, xyz_cloud, run_node


class PointCloudReorganizer(Node):
    def __init__(self):
        super().__init__('pointcloud_reorganizer')
        readonly = ParameterDescriptor(read_only=True)
        self.width = self.declare_parameter('original_width', 800, readonly).value
        self.height = self.declare_parameter('original_height', 600, readonly).value
        input_topic = self.declare_parameter('input_topic', '/camera3D/point_cloud_meters', readonly).value
        output_topic = self.declare_parameter('output_topic', '/camera/depth/color/points', readonly).value
        if self.width <= 0 or self.height <= 1:
            raise ValueError('original_width must be > 0 and original_height > 1')
        self.pub = self.create_publisher(PointCloud2, output_topic, 1)
        self.sub = self.create_subscription(PointCloud2, input_topic, self.callback, qos_profile_sensor_data)
        self.get_logger().info(f'Organize {self.width}x{self.height}: {input_topic} -> {output_topic}')

    def callback(self, msg):
        try:
            if msg.height > 1 and (msg.width, msg.height) != (self.width, self.height):
                raise ValueError(f'Organized input is {msg.width}x{msg.height}, '
                                 f'expected {self.width}x{self.height}')
            if msg.width * msg.height != self.width * self.height:
                raise ValueError(f'Expected {self.width * self.height} points, got {msg.width * msg.height}; '
                                 'pixel order cannot be recovered if invalid points were removed')
            self.pub.publish(xyz_cloud(xyz_array(msg), msg.header, self.width, self.height))
        except (ValueError, TypeError, OverflowError) as exc:
            self.get_logger().error(f'Cannot reorganize point cloud: {exc}', throttle_duration_sec=5.0)


if __name__ == '__main__':
    run_node(PointCloudReorganizer)
