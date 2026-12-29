"""Live Scepter depth input. No bag player, /clock or millimetre converter."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def setup(context):
    package = 'multi_pallet_detection'
    share = get_package_share_directory(package)
    arg = LaunchConfiguration
    raw = '/Scepter/depth/points'
    organized = '/camera/depth/color/points'
    if arg('source').perform(context) == 'sdk':
        # Our depth-only publisher preserves frame width and height from the SDK.
        cloud = raw
        source = Node(package=package, executable='scepter_camera', output='screen',
                      parameters=[{'camera_ip': ParameterValue(arg('camera_ip'), value_type=str),
                                   'use_sim_time': False}],
                      on_exit=Shutdown(reason='Scepter camera stopped'))
    else:
        # The vendor ScepterROS node publishes flat XYZRGB in metres.
        cloud = organized
        source = Node(package=package, executable='dianyunzhuanhuan.py', output='screen',
                      parameters=[{'input_topic': raw, 'output_topic': organized,
                                   'original_width': ParameterValue(arg('width'), value_type=int),
                                   'original_height': ParameterValue(arg('height'), value_type=int),
                                   'use_sim_time': False}],
                      on_exit=Shutdown(reason='Point cloud organizer stopped'))
    detector = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'pallet_detection.launch.py')),
        launch_arguments={
            'input_topic': cloud, 'use_sim_time': 'false',
            'use_simulation': 'true' if arg('profile').perform(context) == 'standard' else 'false',
            'metric_front': 'true' if arg('profile').perform(context) == 'm120' else 'false',
            'params_file': arg('params_file'), 'opencv_show': arg('opencv_show'),
        }.items())
    rviz = Node(package='rviz2', executable='rviz2', output='screen',
                condition=IfCondition(arg('rviz')), remappings=[(organized, cloud)],
                arguments=['-d', os.path.join(share, 'rviz', 'pallet_detection.rviz'),
                           '-f', 'Scepter_points_frame'], parameters=[{'use_sim_time': False}])
    return [source, detector, rviz]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('source', default_value='sdk', choices=['sdk', 'external'],
                              description='Start the bundled SDK or consume an existing ScepterROS publisher'),
        DeclareLaunchArgument('camera_ip', default_value='', description='Empty requires exactly one camera'),
        DeclareLaunchArgument('width', default_value='800', description='External flat cloud width'),
        DeclareLaunchArgument('height', default_value='600', description='External flat cloud height'),
        DeclareLaunchArgument('profile', default_value='standard', choices=['standard', 'real', 'm120'],
                              description='m120 selects metric front-face fitting and dedicated pose topics.'),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('opencv_show', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=setup),
    ])
