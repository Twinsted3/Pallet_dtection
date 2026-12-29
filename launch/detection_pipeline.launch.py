"""Launch unit converter, reorganizer, detector and optional RViz2."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('multi_pallet_detection')
    arg = LaunchConfiguration
    sim_time = ParameterValue(arg('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('use_simulation', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('metric_front', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('opencv_show', default_value=''),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('raw_topic', default_value='/camera3D/point_cloud'),
        DeclareLaunchArgument('meters_topic', default_value='/camera3D/point_cloud_meters'),
        DeclareLaunchArgument('output_topic', default_value='/camera/depth/color/points'),
        DeclareLaunchArgument('original_width', default_value='800'),
        DeclareLaunchArgument('original_height', default_value='600'),
        DeclareLaunchArgument('scale', default_value='0.001'),
        DeclareLaunchArgument('frame_id', default_value='depth_camera_frame',
            description='RViz fixed frame only; pointcloud headers remain unchanged'),
        Node(package='multi_pallet_detection', executable='pointcloud_unit_converter.py',
             name='pointcloud_unit_converter', output='screen', parameters=[{
                 'use_sim_time': sim_time, 'input': arg('raw_topic'), 'output': arg('meters_topic'),
                 'scale': ParameterValue(arg('scale'), value_type=float)}]),
        Node(package='multi_pallet_detection', executable='dianyunzhuanhuan.py',
             name='pointcloud_reorganizer', output='screen', parameters=[{
                 'use_sim_time': sim_time, 'input_topic': arg('meters_topic'), 'output_topic': arg('output_topic'),
                 'original_width': ParameterValue(arg('original_width'), value_type=int),
                 'original_height': ParameterValue(arg('original_height'), value_type=int)}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'pallet_detection.launch.py')),
             launch_arguments=({name: arg(name) for name in
                 ('use_sim_time', 'use_simulation', 'metric_front', 'params_file', 'opencv_show')} | {'input_topic': arg('output_topic')}).items()),
        Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(arg('rviz')),
             arguments=['-d', os.path.join(share, 'rviz', 'pallet_detection.rviz'), '-f', arg('frame_id')],
             parameters=[{'use_sim_time': sim_time}]),
    ])
