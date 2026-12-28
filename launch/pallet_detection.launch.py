"""Detector-only launch; preserves the two original ROS1 parameter profiles."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_detector(context):
    share = get_package_share_directory('multi_pallet_detection')
    simulation = LaunchConfiguration('use_simulation').perform(context).lower() == 'true'
    custom = LaunchConfiguration('params_file').perform(context)
    params_file = custom or os.path.join(share, 'config',
        'pallet_detection.yaml' if simulation else 'pallet_detection_real.yaml')
    overrides = {
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
        'input_topic': LaunchConfiguration('input_topic'),
        'template_directory': LaunchConfiguration('template_directory'),
    }
    # Empty means preserve the YAML value. Explicit true/false enables headless runs.
    show = LaunchConfiguration('opencv_show').perform(context).lower()
    if show:
        if show not in ('true', 'false'):
            raise ValueError('opencv_show must be empty, true or false')
        overrides['opencv_show'] = show == 'true'
    return [Node(package='multi_pallet_detection', executable='pallet_detection',
                 name='pallet_detection', output='screen', parameters=[params_file, overrides])]


def generate_launch_description():
    share = get_package_share_directory('multi_pallet_detection')
    return LaunchDescription([
        DeclareLaunchArgument('use_simulation', default_value='true', choices=['true', 'false'],
            description='Select original ROS1 parameter profile; independent of simulation clock'),
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('input_topic', default_value='/camera/depth/color/points'),
        DeclareLaunchArgument('template_directory', default_value=os.path.join(share, 'template', 'pallet1cell1cm.png')),
        DeclareLaunchArgument('opencv_show', default_value=''),
        OpaqueFunction(function=launch_detector),
    ])
