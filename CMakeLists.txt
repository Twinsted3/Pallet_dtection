cmake_minimum_required(VERSION 3.16)
project(multi_pallet_detection LANGUAGES C CXX)
if(POLICY CMP0144)
  # PCL resets policies to CMake 3.10 before looking up FLANN.
  set(CMAKE_POLICY_DEFAULT_CMP0144 NEW)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters segmentation search features)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Eigen3 REQUIRED)
find_package(OpenMP QUIET COMPONENTS CXX)

add_executable(pallet_detection src/pallet_detection.cpp)
ament_target_dependencies(pallet_detection PUBLIC
  rclcpp rcl_interfaces ament_index_cpp sensor_msgs geometry_msgs
  tf2 tf2_geometry_msgs pcl_conversions)
target_include_directories(pallet_detection SYSTEM PRIVATE ${PCL_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pallet_detection PRIVATE
  ${PCL_LIBRARIES} ${OpenCV_LIBS} Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(pallet_detection PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS pallet_detection DESTINATION lib/${PROJECT_NAME})

# The SDK looks up Config and Drivers beside its shared library.
set(scepter "${CMAKE_CURRENT_SOURCE_DIR}/vendor/scepter")
set(scepter_lib "${scepter}/${CMAKE_SYSTEM_PROCESSOR}")
if(NOT EXISTS "${scepter_lib}/libScepter_api.so")
  message(FATAL_ERROR "Missing Scepter SDK for ${CMAKE_SYSTEM_PROCESSOR}: ${scepter_lib}")
endif()
add_executable(scepter_camera src/scepter_camera.cpp)
ament_target_dependencies(scepter_camera PUBLIC rclcpp sensor_msgs)
target_include_directories(scepter_camera PRIVATE "${scepter}/Include")
target_link_libraries(scepter_camera PRIVATE "${scepter_lib}/libScepter_api.so")
set_target_properties(scepter_camera PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS scepter_camera DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY "${scepter_lib}/" DESTINATION lib/${PROJECT_NAME})
install(FILES "${scepter}/LICENSE" DESTINATION share/${PROJECT_NAME}/scepter)
install(PROGRAMS
  scripts/pallet_panel.py
  scripts/pointcloud_unit_converter.py scripts/dianyunzhuanhuan.py
  scripts/check_pc_range.py scripts/check_organized_success.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/pallet_panel.html scripts/pointcloud_utils.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config template rviz DESTINATION share/${PROJECT_NAME})
install(FILES M120.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  add_executable(test_pallet_front test/pallet_front.cpp)
  add_test(NAME pallet_front COMMAND test_pallet_front)
  add_executable(test_cloud_sampling test/cloud_sampling.cpp)
  add_test(NAME cloud_sampling COMMAND test_cloud_sampling)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(m120_assets test/test_m120_assets.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test)
  ament_add_pytest_test(pallet_panel test/test_pallet_panel.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/scripts)
  ament_add_pytest_test(pointcloud_layout test/test_pointcloud_layout.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/scripts)
endif()
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env/fastdds.sh.in")
ament_package()
