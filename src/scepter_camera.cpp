// Depth-only adaptation of ScepterROS/scepter_manager.cpp. See vendor/scepter/LICENSE.
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include "Scepter_api.h"

using namespace std::chrono_literals;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

static void check(ScStatus status, const char *operation)
{
    if (status != SC_OK)
        throw std::runtime_error(std::string(operation) + " failed, SDK status " + std::to_string(status));
}

struct Camera
{
    ScDeviceHandle handle = nullptr;
    bool streaming = false;

    Camera() { check(scInitialize(), "scInitialize"); }
    ~Camera()
    {
        if (streaming) scStopStream(handle);
        if (handle) scCloseDevice(&handle);
        scShutdown();
    }

    void start(const std::string &ip)
    {
        if (!ip.empty()) {
            check(scOpenDeviceByIP(ip.c_str(), &handle), "scOpenDeviceByIP");
        } else {
            uint32_t count = 0;
            check(scGetDeviceCount(&count, 3000), "scGetDeviceCount");
            if (!count) throw std::runtime_error("No Scepter camera found. Check power, network and camera_ip.");
            if (count != 1) throw std::runtime_error("Multiple cameras found. Specify camera_ip:=<IP>.");
            ScDeviceInfo info{};
            check(scGetDeviceInfoList(1, &info), "scGetDeviceInfoList");
            RCLCPP_INFO(rclcpp::get_logger("scepter_camera"), "Scepter %s at %s", info.serialNumber, info.ip);
            check(scOpenDeviceBySN(info.serialNumber, &handle), "scOpenDeviceBySN");
        }
        check(scStartStream(handle), "scStartStream");
        streaming = true;
    }
};

static void publish_depth(rclcpp::Node &node)
{
    const auto ip = node.declare_parameter<std::string>("camera_ip", "");
    auto pub = node.create_publisher<PointCloud2>("/Scepter/depth/points", rclcpp::SensorDataQoS().keep_last(1));
    Camera camera;
    camera.start(ip);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node.get_node_base_interface());
    PointCloud2 msg;
    msg.header.frame_id = "Scepter_points_frame";
    msg.is_dense = false;
    sensor_msgs::PointCloud2Modifier(msg).setPointCloud2Fields(3,
        "x", 1, PointField::FLOAT32, "y", 1, PointField::FLOAT32, "z", 1, PointField::FLOAT32);
    static_assert(sizeof(ScVector3f) == 3 * sizeof(float));
    std::vector<ScVector3f> points;
    auto last_depth = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
        executor.spin_some();
        const auto start = std::chrono::steady_clock::now();
        ScFrameReady ready{};
        const auto status = scGetFrameReady(camera.handle, 1200, &ready);
        if (!rclcpp::ok()) break;
        if (status != SC_GET_FRAME_READY_TIME_OUT) check(status, "scGetFrameReady");
        if (status != SC_OK || !ready.depth) {
            if (std::chrono::steady_clock::now() - last_depth > 5s)
                throw std::runtime_error("No depth frames for 5 seconds. Check camera stream and restart.");
            continue;
        }
        ScFrame frame{};
        check(scGetFrame(camera.handle, SC_DEPTH_FRAME, &frame), "scGetFrame");
        const auto acquired = std::chrono::steady_clock::now();
        msg.header.stamp = node.now();
        const size_t n = static_cast<size_t>(frame.width) * frame.height;
        if (!frame.pFrameData || !frame.width || frame.height < 2 ||
            frame.pixelFormat != SC_PIXEL_FORMAT_DEPTH_MM16 || frame.dataLen < n * sizeof(ScDepthPixel))
            throw std::runtime_error("Invalid Scepter depth frame");
        if (msg.width != frame.width || msg.height != frame.height) {
            msg.width = frame.width;
            msg.height = frame.height;
            msg.row_step = msg.width * msg.point_step;
            msg.data.resize(n * msg.point_step);
            points.resize(n);
            RCLCPP_INFO(node.get_logger(), "Scepter depth %ux%u, organized XYZ in metres on %s",
                        msg.width, msg.height, pub->get_topic_name());
        }
        check(scConvertDepthFrameToPointCloudVector(camera.handle, &frame, points.data()),
              "scConvertDepthFrameToPointCloudVector");
        // Keep every pixel, including invalid ones. Convert millimetres exactly once.
        constexpr float invalid = std::numeric_limits<float>::quiet_NaN();
        for (auto &p : points) {
            if (p.z > 0 && p.z < 65535 && std::isfinite(p.x) && std::isfinite(p.y))
                p = {p.x / 1000.f, p.y / 1000.f, p.z / 1000.f};
            else
                p = {invalid, invalid, invalid};
        }
        std::memcpy(msg.data.data(), points.data(), msg.data.size());
        const auto previous = last_depth;
        last_depth = std::chrono::steady_clock::now();
        if (rclcpp::ok()) pub->publish(msg);
        using Millis = std::chrono::duration<double, std::milli>;
        RCLCPP_INFO_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
            "Scepter ms interval=%.2f wait=%.2f convert=%.2f publish=%.2f",
            Millis(last_depth - previous).count(),
            Millis(acquired - start).count(), Millis(last_depth - acquired).count(),
            Millis(std::chrono::steady_clock::now() - last_depth).count());
    }
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        auto node = std::make_shared<rclcpp::Node>("scepter_camera");
        publish_depth(*node);
    } catch (const std::exception &error) {
        if (rclcpp::ok()) {
            RCLCPP_ERROR(rclcpp::get_logger("scepter_camera"), "%s", error.what());
            result = 1;
        }
    }
    rclcpp::shutdown();
    return result;
}
