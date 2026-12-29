#include "cloud_sampling.hpp"
#include "pallet_front.hpp"
#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tf2/LinearMath/Quaternion.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <Eigen/Dense>
#include <tf2/LinearMath/Matrix3x3.hpp>

#include <pcl/conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/centroid.h>

/* Plane Segmentation */
#include <pcl/sample_consensus/model_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include <pcl/filters/extract_indices.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/segmentation/extract_clusters.h>

#include <pcl/io/pcd_io.h>
#include <pcl/search/search.h>
#include <pcl/search/kdtree.h>
#include <pcl/features/normal_3d.h>
#ifdef _OPENMP
#include <omp.h>
#include <pcl/features/normal_3d_omp.h>
#endif
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/region_growing.h>
#include <pcl/features/integral_image_normal.h>
#include <pcl/features/organized_edge_detection.h>
#include <pcl/filters/conditional_removal.h>

#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/imgcodecs.hpp"


#include <cmath>

/* type define */
typedef pcl::PointCloud<pcl::PointXYZ> pcl_PointCloud;
typedef pcl::PointCloud<pcl::PointXYZRGB> pcl_PointCloudRGB;
typedef pcl::PointCloud<pcl::PointNormal> PointCloudN;


class PalletDetection : public rclcpp::Node
{
private:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_filtered_pointcloud_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_ground_filtered_pointcloud_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_pallet_pointcloud_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_front_edge_pointcloud_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_rgb_pointcloud;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_pallet_pose_;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub_pallet_pose_kalman_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_pallet_gt_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_point_cloud_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_validator_;
    rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr parameter_updater_;

    /* Pointcloud cutoff */
    double min_x_cutoff_;
    double max_x_cutoff_;
    double min_y_cutoff_;
    double max_y_cutoff_;
    double min_z_cutoff_;
    double max_z_cutoff_;
    int downsample_scale_ = 2;

    /* Pointcloud remove floor */
    double floor_distance_thresh_;
    bool active_remove_floor_;

    /* Pointcloud segementation */
    bool active_segment_;
    bool opencv_show_;
    int min_cluster_size_;
    int max_cluster_size_;
    int neighbor_number_;
    double curvature_thres_;
    double smooth_thresh_;
    int k_search_;

    /* Pointcloud normal estimation */
    int normal_estimation_method_;
    bool border_policy_ignore_;
    bool publish_normal_;
    double normal_smoothing_size_;
    double max_depth_change_factor_;
    bool depth_dependent_smoothing_;

    /* Template matching */
    std::string template_directory_;
    cv::Mat templ_img_;
    cv::Mat source_img_;
    cv::Mat result_img_;
    int match_method_{0};
    bool template_matching_show_;
    double scale_par_;
    double min_scale_;
    double max_scale_;
    bool manual_scale_;
    double thres_;
    double optimal_scale_{0.0}, last_optimal_scale_{0.0};
    double change_thres_;
    double scale_change_rate_;
    bool tm_quality_;

    /* Kalman filter */
    Eigen::Vector3d init_pose_;
    Eigen::Matrix3d init_cov_;
    Eigen::Vector3d tracking_pose_;
    Eigen::Matrix3d tracking_cov_;
    double process_noise_;
    double measure_noise_;
    double pallet_gt_x_;
    double pallet_gt_y_;
    double pallet_gt_yaw_;

    /* Common variables */
    pcl_PointCloud::Ptr cloud_{new pcl_PointCloud};
    std::vector<size_t> pixels_;
    uint32_t width_ = 0, height_ = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous_frame_{};
    struct Timing {
        detection::Samples samples;
        size_t roi = 0, remaining = 0;
        double filter = 0, floor = 0, segment = 0, match = 0;
    };
    static double ms(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    pcl::PointXY pallet_point_xy_;
    geometry_msgs::msg::PoseStamped pallet_pose_;
    geometry_msgs::msg::PoseStamped pallet_pose_output_;
    geometry_msgs::msg::PoseStamped pallet_pose_gt_;
    double pallet_yaw_angle_;

    bool have_pose_ = false;
    bool metric_front_ = false;
    std::unique_ptr<front::Model> front_model_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr front_frames_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr front_pose_;

public:

    PalletDetection() : rclcpp::Node("pallet_detection")
    {
        rcl_interfaces::msg::ParameterDescriptor read_only;
        read_only.read_only = true;
        /* Get Param */
        /* Cut off distnace */
        min_x_cutoff_ = declare_parameter<double>("min_x_cutoff", -0.7);
        max_x_cutoff_ = declare_parameter<double>("max_x_cutoff", 0.7);
        min_y_cutoff_ = declare_parameter<double>("min_y_cutoff", -0.7);
        max_y_cutoff_ = declare_parameter<double>("max_y_cutoff", 0.7);
        min_z_cutoff_ = declare_parameter<double>("min_z_cutoff", 2.2);
        max_z_cutoff_ = declare_parameter<double>("max_z_cutoff", 4.0);
        downsample_scale_ = declare_parameter<int>("downsample_scale", 2);

        /* Ground filter */
        active_remove_floor_ = declare_parameter<bool>("active_remove_floor", true);
        floor_distance_thresh_ = declare_parameter<double>("floor_distance_thresh", 0.01);

        /* Plane segmentation */
        metric_front_ = declare_parameter<bool>("metric_front", false, read_only);
        active_segment_ = declare_parameter<bool>("active_segment", !metric_front_);
        opencv_show_ = declare_parameter<bool>("opencv_show", false);
        min_cluster_size_ = declare_parameter<int>("min_cluster_size", 1000);
        max_cluster_size_ = declare_parameter<int>("max_cluster_size", 1000000);
        neighbor_number_ = declare_parameter<int>("neighbor_number", 50);
        curvature_thres_ = declare_parameter<double>("curvature_thres", 50.0);
        smooth_thresh_ = declare_parameter<double>("smooth_thresh", 2.0);        //angle degree
        k_search_ = declare_parameter<int>("k_search", 20);

        /* Normal estimation */
        normal_estimation_method_ = declare_parameter<int>("normal_estimation_method", 1);
        border_policy_ignore_ = declare_parameter<bool>("border_policy_ignore", false);
        publish_normal_ = declare_parameter<bool>("publish_normal", true);
        normal_smoothing_size_ = declare_parameter<double>("normal_smoothing_size", 20.0);
        max_depth_change_factor_ = declare_parameter<double>("max_depth_change_factor", 0.02);
        depth_dependent_smoothing_ = declare_parameter<bool>("depth_dependent_smoothing", false);

        /* template matching */
        template_directory_ = declare_parameter<std::string>("template_directory", ament_index_cpp::get_package_share_directory("multi_pallet_detection") +
            (metric_front_ ? "/template/pallet_m120_1px_cm.png" : "/template/pallet1cell1cm.png"), read_only);
        match_method_ = declare_parameter<int>("match_method", 0);
        template_matching_show_ = declare_parameter<bool>("template_matching_show", false);
        scale_par_ = declare_parameter<double>("scale_par", 1.0);
        min_scale_ = declare_parameter<double>("min_scale", 0.9);
        max_scale_ = declare_parameter<double>("max_scale", 1.6);
        manual_scale_ = declare_parameter<bool>("manual_scale", false);
        thres_ = declare_parameter<double>("thres", metric_front_ ? 0.65 : 1.0);
        change_thres_ = declare_parameter<double>("change_thres", 0.2);
        scale_change_rate_ = declare_parameter<double>("scale_change_rate_", 0.01);

        templ_img_ = cv::imread(template_directory_, cv::IMREAD_GRAYSCALE);
        if (templ_img_.empty()) {
            throw std::runtime_error("Cannot read pallet template: " + template_directory_);
        }

        if (metric_front_) {
            front_model_ = std::make_unique<front::Model>(templ_img_.data, templ_img_.cols,
                                                         templ_img_.rows, int(templ_img_.step[0]));
            front_frames_ = create_publisher<geometry_msgs::msg::PoseArray>("pd_pallet_front", 1);
            front_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("pd_pallet_front_pose", 1);
        }

        /* kalman filter */
        process_noise_ = declare_parameter<double>("process_noise", 0.001);
        measure_noise_ = declare_parameter<double>("measure_noise", 0.02);
        pallet_gt_x_ = declare_parameter<double>("pallet_gt_x", 0.02);
        pallet_gt_y_ = declare_parameter<double>("pallet_gt_y", 0.02);
        pallet_gt_yaw_ = declare_parameter<double>("pallet_gt_yaw", 0.02);

        if (metric_front_ && active_segment_)
            throw std::invalid_argument("m120 requires active_segment=false (legacy region growing)");
        const auto validation = validateParameters({});
        if (!validation.successful) throw std::invalid_argument(validation.reason);
        const auto input_topic = declare_parameter<std::string>(
            "input_topic", "/camera/depth/color/points", read_only);
        sub_point_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            input_topic, rclcpp::SensorDataQoS().keep_last(1),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
                try {
                    const auto start = Clock::now();
                    const double interval = previous_frame_ == Clock::time_point{} ? 0.0 :
                        std::chrono::duration<double, std::milli>(start - previous_frame_).count();
                    previous_frame_ = start;
                    Timing t;
                    pointCloudCallback(msg, t);
                    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                        "sampled=%zu zero=%zu invalid=%zu roi=%zu remaining=%zu | ms filter=%.2f "
                        "floor=%.2f segment=%.2f match=%.2f total=%.2f interval=%.2f",
                        size_t(width_) * height_, t.samples.zeros, t.samples.invalid, t.roi,
                        t.remaining, t.filter, t.floor, t.segment, t.match, ms(start), interval);
                }
                catch (const std::exception &e) {
                    RCLCPP_ERROR(get_logger(), "Point cloud processing failed: %s", e.what());
                }
            });
        // Reliable outputs also support best-effort RViz subscribers.
        pub_filtered_pointcloud_ = create_publisher<sensor_msgs::msg::PointCloud2>("pd_filtered_pointcloud", 1);
        pub_ground_filtered_pointcloud_ = create_publisher<sensor_msgs::msg::PointCloud2>("pd_ground_filtered_pointcloud", 1);
        pub_pallet_pointcloud_ = create_publisher<sensor_msgs::msg::PointCloud2>("pd_pallet_pointcloud", 1);
        pub_front_edge_pointcloud_ = create_publisher<sensor_msgs::msg::PointCloud2>("pd_front_edge_pointcloud", 1);
        pub_rgb_pointcloud = create_publisher<sensor_msgs::msg::PointCloud2>("pd_pallet_rgb_pointcloud", 1);

        if (!metric_front_) {
            pub_pallet_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("pd_pallet_pose", 1);
            pub_pallet_pose_kalman_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("pd_pallet_pose_kalman", 1);
            pub_pallet_gt_ = create_publisher<geometry_msgs::msg::PoseStamped>("pd_pallet_pose_gt", 1);
        }
        parameter_validator_ = add_on_set_parameters_callback(
            [this](const std::vector<rclcpp::Parameter> &parameters) {
                return validateParameters(parameters);
            });
        parameter_updater_ = add_post_set_parameters_callback(
            [this](const std::vector<rclcpp::Parameter> &parameters) {
                updateParameters(parameters);
            });
        RCLCPP_INFO(get_logger(), "Pallet detector ready; input=%s mode=%s template=%s",
            input_topic.c_str(), metric_front_ ? "m120" : (active_segment_ ? "region" : "mask"),
            template_directory_.c_str());

        // Pose in the coordinate of camera, ignore y, then only have the coordinate of x, z, pitch
        init_pose_.x() = 0; init_pose_.y() = 2; init_pose_.z() = M_PI/2;
        init_cov_.setIdentity(); init_cov_(0,0) = 10; init_cov_(1,1) = 10; init_cov_(2,2) = 10;

        tracking_pose_ = init_pose_;
        tracking_cov_ = init_cov_;
    }

    void groundFilter()
    {
        if (cloud_->size() < 3) return;
        pcl::SACSegmentation<pcl::PointXYZ> seg;
        seg.setOptimizeCoefficients(true);
        if (metric_front_) {
            // Require a ground normal near optical Y. A dominant front plane
            // facing the camera must never be removed as the floor.
            seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
            seg.setAxis(Eigen::Vector3f::UnitY());
            seg.setEpsAngle(25.0 * M_PI / 180.0);
        } else {
            seg.setModelType(pcl::SACMODEL_PLANE);
        }
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(floor_distance_thresh_);
        seg.setInputCloud(cloud_);
        pcl::ModelCoefficients coefficients;
        pcl::PointIndices floor;
        seg.segment(floor, coefficients);
        if (metric_front_) {
            if (floor.indices.size() < 200 || coefficients.values.size() < 4 ||
                std::abs(coefficients.values[1]) < std::cos(25.0 * M_PI / 180.0)) return;
            // Flat patches on the pallet are short along the optical axis.
            float near_z = std::numeric_limits<float>::infinity(), far_z = 0;
            for (int i : floor.indices) {
                near_z = std::min(near_z, cloud_->points[i].z);
                far_z = std::max(far_z, cloud_->points[i].z);
            }
            if (far_z-near_z < 0.30f) return;
        }
        // Preserve row order and the pixel map even if inliers are unsorted.
        for (int i : floor.indices) pixels_[i] = SIZE_MAX;
        size_t kept = 0;
        for (size_t i = 0; i < pixels_.size(); ++i) {
            if (pixels_[i] == SIZE_MAX) continue;
            cloud_->points[kept] = cloud_->points[i];
            pixels_[kept++] = pixels_[i];
        }
        pixels_.resize(kept);
        cloud_->resize(kept);
    }

    template<class Cloud>
    void initImageCloud(Cloud &out)
    {
        typename Cloud::PointType missing;
        missing.x = missing.y = missing.z = std::numeric_limits<float>::quiet_NaN();
        out.width = width_;
        out.height = height_;
        out.is_dense = false;
        out.points.assign(size_t(width_) * height_, missing);
    }

    void publishOrganized(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pub,
                          const std_msgs::msg::Header &header)
    {
        if (!pub->get_subscription_count()) return;
        pcl_PointCloud out;
        initImageCloud(out);
        for (size_t i = 0; i < pixels_.size(); ++i)
            out.points[pixels_[i]] = cloud_->points[i];
        publishCloud(pub, out, header);
    }

    bool makeMask(const std_msgs::msg::Header &header)
    {
        source_img_.create(height_, width_, CV_8UC1);
        source_img_.setTo(0);
        if (!active_segment_) {
            for (size_t pixel : pixels_) source_img_.data[pixel] = 255;
            return true;
        }
        if (cloud_->size() < size_t(min_cluster_size_)) return false;
        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
        pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
#ifdef _OPENMP
        pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> estimator(std::min(4, omp_get_max_threads()));
#else
        pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> estimator;
#endif
        estimator.setSearchMethod(tree);
        estimator.setInputCloud(cloud_);
        estimator.setKSearch(k_search_);
        estimator.compute(*normals);

        pcl::RegionGrowing<pcl::PointXYZ, pcl::Normal> reg;
        reg.setMinClusterSize(min_cluster_size_);
        reg.setMaxClusterSize(max_cluster_size_);
        reg.setSearchMethod(tree);
        reg.setNumberOfNeighbours(neighbor_number_);
        reg.setInputCloud(cloud_);
        reg.setInputNormals(normals);
        reg.setSmoothnessThreshold(smooth_thresh_ / 180.0 * M_PI);
        reg.setCurvatureThreshold(curvature_thres_);
        std::vector<pcl::PointIndices> clusters;
        reg.extract(clusters);
        if (clusters.empty()) return false;

        // The mask depends on cluster membership, never on random display colors.
        const auto &selected = clusters.front().indices;
        for (int i : selected) source_img_.data[pixels_[i]] = 255;
        if (pub_rgb_pointcloud->get_subscription_count()) {
            pcl_PointCloudRGB out;
            initImageCloud(out);
            for (int i : selected) {
                const auto &p = cloud_->points[i];
                auto &q = out.points[pixels_[i]];
                q.x = p.x;
                q.y = p.y;
                q.z = p.z;
                q.r = q.g = q.b = 255;
            }
            publishCloud(pub_rgb_pointcloud, out, header);
        }
        return true;
    }

    /* Template Matching */
    bool templateMatchingPallet(cv::Mat img, cv::Mat templ, cv::Mat output,
                    double &max_point, pcl::PointXY &pallet_xy)
    {
        if (img.empty() || templ.empty()) return false;


        cv::Mat result;
        const bool squared_difference = match_method_ == cv::TM_SQDIFF ||
                                        match_method_ == cv::TM_SQDIFF_NORMED;

        cv::Point matchLoc;
        cv::Point minLoc;
        cv::Point maxLoc;
        double minVal;
        double maxVal;

        // Scale template to match the size of the image
        if (manual_scale_)  optimal_scale_ = scale_par_;
        else  // auto
        {
            double best_score = squared_difference ? std::numeric_limits<double>::infinity() :
                                                    -std::numeric_limits<double>::infinity();
            bool found_scale = false;

            cv::Point min_loc_optimal;
            cv::Point max_loc_optimal;

            cv::Mat templ_scale;
            templ.copyTo(templ_scale);

            int original_temp_col = templ.cols;
            int original_temp_row = templ.rows;

            for(int i = min_scale_*10; i <= max_scale_*10; i++)
            {
                const double candidate_scale = double(i)/10;
                if (original_temp_col*candidate_scale < 1 || original_temp_row*candidate_scale < 1) continue;
                cv::resize(templ, templ_scale, cv::Size(original_temp_col*candidate_scale,
                            original_temp_row*candidate_scale), candidate_scale, candidate_scale);
                if((templ_scale.cols >= img.cols) || (templ_scale.rows >= img.rows)) break;

                cv::matchTemplate(img, templ_scale, result, match_method_);
                cv::minMaxLoc(result, &minVal, &maxVal, &minLoc, &maxLoc, cv::Mat());
                // RCLCPP_DEBUG(get_logger(), "scale: : %f", candidate_scale);
                // RCLCPP_DEBUG(get_logger(), "maxVal: %f", maxVal);
                if (squared_difference ? minVal < best_score : maxVal > best_score)
                {
                    best_score = squared_difference ? minVal : maxVal;
                    optimal_scale_ = candidate_scale;
                    found_scale = true;
                }
            }
            if (!found_scale) return false;
        }
        // RCLCPP_DEBUG(get_logger(), "Optimal scale found: %f", optimal_scale_);
        // Smooth automatic estimates only. Manual values take effect immediately.
        if (!manual_scale_ && (std::abs(optimal_scale_ - last_optimal_scale_) >= change_thres_) && (last_optimal_scale_ > 0.0))
        {
            RCLCPP_DEBUG(get_logger(), "Adjust optimal scale");
            if(optimal_scale_ > last_optimal_scale_) optimal_scale_ = last_optimal_scale_ + scale_change_rate_;
            else optimal_scale_ = last_optimal_scale_ - scale_change_rate_;
        }

        // RCLCPP_DEBUG(get_logger(), "Optimal scale: %f", optimal_scale_);
        // RCLCPP_DEBUG(get_logger(), " Last optimal scale: %f", last_optimal_scale_);

        if (optimal_scale_ <= 0 || templ.cols*optimal_scale_ < 1 || templ.rows*optimal_scale_ < 1)
            return false;
        cv::resize(templ, templ, cv::Size(templ.cols*optimal_scale_,
                templ.rows*optimal_scale_), optimal_scale_, optimal_scale_);

        last_optimal_scale_ = optimal_scale_;
        if((templ.cols >= img.cols) || (templ.rows >= img.rows))
        {
            RCLCPP_DEBUG(get_logger(), "Template is bigger than image");
            return 0;
        }
        else
        {
            cv::matchTemplate(img, templ, result, match_method_);
            cv::minMaxLoc(result, &minVal, &maxVal, &minLoc, &maxLoc, cv::Mat());
            double threshold = thres_;
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "Template matching score: %f",
                                 squared_difference ? minVal : maxVal);
            if (squared_difference ? minVal < threshold : maxVal > threshold)
            {
                matchLoc = squared_difference ? minLoc : maxLoc;

                RCLCPP_DEBUG(get_logger(), "Optimal scale: %f", optimal_scale_);

                // RCLCPP_DEBUG(get_logger(), "minVal: %f", minVal);
                double pose_x_local = double (matchLoc.x) + double (templ.cols)/2;
                double pose_y_local = double (matchLoc.y) + double (templ.rows)/2;

                double center_x = double(img.cols)/2;
                double center_y = double(img.rows)/2;

                double pose_x_camera_frame = ((pose_x_local - center_x)/optimal_scale_)/100;
                double pose_y_camera_frame = ((pose_y_local - center_y)/optimal_scale_)/100;

                pallet_xy.x = pose_x_camera_frame;
                pallet_xy.y = pose_y_camera_frame;

                // std::cout << "pose camera x, y: " << pose_x_camera_frame << ", " << pose_y_camera_frame << std::endl;

                if(opencv_show_ && (std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY")))
                {
                    // cv::imshow( "Segment Image", img);
                    if(template_matching_show_)
                    {
                        cv::cvtColor(img, output, cv::COLOR_GRAY2BGR);
                        cv::rectangle(output, cv::Rect(matchLoc, templ.size()), cv::Scalar(255, 0, 0), 2);
                        cv::imshow("Template Matching", output);
                        // cv::imshow( "Template image", templ);
                    }
                    cv::waitKey(1);
                }

                max_point = maxVal;
                return 1;
            }
            else
            {
                RCLCPP_DEBUG(get_logger(), "Template matching not enough quality");
                return 0;
            }
        }
    }

    void kalmanFilter(Eigen::Vector3d &est_pose, Eigen::Matrix3d &est_cov,
                    const Eigen::Vector3d &measure_pose, const Eigen::Matrix3d &measure_cov, bool measurement_avai)
    {
    //kalman update on pose vectors and covariance
        Eigen::Vector3d predict_state;
        Eigen::Matrix3d predict_cov, Rk, Sk, Kk, Ik, Sk_inv;
        Ik.setIdentity();
        Eigen::Vector3d yk;
        Eigen::Vector3d relative_pose;

        bool wtf;
        double det;

        // predict model
        predict_state = 1*est_pose;
        predict_cov = est_cov + process_noise_*Eigen::Matrix3d::Identity();

        if (measurement_avai)
        {
            relative_pose = measure_pose  - est_pose;

            yk = relative_pose;

            Rk = measure_cov;
            Sk = predict_cov + Rk;
            Sk.computeInverseAndDetWithCheck(Sk_inv, det, wtf);
            if (!wtf)
            {
                RCLCPP_WARN(get_logger(), "Matrix not invertible");
                return;
            }
            Kk = predict_cov*Sk_inv;

            est_pose = est_pose + Kk*yk;
            est_cov = (Ik - Kk)*est_cov;
        }
        else
        {
            est_pose = predict_state;
            est_cov = predict_cov;
        }

        // std::cout << "kalman filter output: " << std::endl << predict_state << std::endl;
        // std::cout << "estimate covariance: " << std::endl << est_pose << std::endl;
        // std::cout << " covariance: " << std::endl << predict_cov << std::endl;
    }

    void processFront(const std_msgs::msg::Header &header, Timing &timing)
    {
        front::Timing stages;
        const auto result = front::detect(cloud_->points, *front_model_, thres_, &stages);
        timing.segment = stages.segment;
        timing.match = stages.match;
        geometry_msgs::msg::PoseArray frame;
        frame.header = header;
        if (result.accepted) {
            geometry_msgs::msg::PoseStamped pose;
            pose.header = header;
            pose.pose.position.x = result.center.x;
            pose.pose.position.y = result.center.y;
            pose.pose.position.z = result.center.z;
            // The columns are the pallet basis in the camera optical frame.
            const auto &u = result.right;
            const auto &v = result.down;
            const auto &n = result.normal;
            tf2::Matrix3x3 rotation(u.x,v.x,n.x, u.y,v.y,n.y, u.z,v.z,n.z);
            tf2::Quaternion q;
            rotation.getRotation(q);
            q.normalize();
            pose.pose.orientation = tf2::toMsg(q);
            frame.poses.push_back(pose.pose);
            front_pose_->publish(pose);
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "M120 detected score=%.3f threshold=%.3f center_m=(%.3f,%.3f,%.3f) "
                "angle_y_deg=%+.2f deck=%.2f min_foot=%.2f max_gap_fill=%.2f",
                result.score, thres_, result.center.x, result.center.y, result.center.z,
                result.angle()*180/M_PI, result.deck_fill, result.min_foot, result.max_gap_fill);
        } else {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "M120 rejected reason=%s score=%.3f threshold=%.3f deck=%.2f min_foot=%.2f max_gap_fill=%.2f",
                result.reason, result.score, thres_, result.deck_fill, result.min_foot, result.max_gap_fill);
        }
        // Empty on a miss. Never publish an old position with the new stamp.
        front_frames_->publish(frame);
        if (pub_rgb_pointcloud->get_subscription_count()) {
            pcl_PointCloudRGB out;
            initImageCloud(out);
            for (auto i : result.indices) {
                auto &q = out.points[pixels_[i]];
                const auto &p = cloud_->points[i];
                q.x = p.x; q.y = p.y; q.z = p.z;
                q.r = result.accepted ? 0 : 255; q.g = result.accepted ? 255 : 140; q.b = 0;
            }
            publishCloud(pub_rgb_pointcloud, out, header);
        }
        if (opencv_show_ && template_matching_show_ &&
            (std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY"))) {
            cv::Mat display(height_, width_, CV_8UC3, cv::Scalar(0,0,0));
            for (auto pixel : pixels_) display.ptr<cv::Vec3b>()[pixel] = cv::Vec3b(100,100,100);
            for (auto i : result.indices)
                display.ptr<cv::Vec3b>()[pixels_[i]] = result.accepted ?
                    cv::Vec3b(0,255,0) : cv::Vec3b(0,140,255);
            cv::putText(display, cv::format("%s %.3f", result.reason, result.score),
                        cv::Point(5,18), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255,255,255));
            cv::imshow("M120 front", display);
            cv::waitKey(1);
        }
    }

    void pointCloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg, Timing &t)
    {
        width_ = height_ = 0;
        if (msg->width == 0 || msg->height <= 1 || msg->point_step == 0 ||
            static_cast<uint64_t>(msg->row_step) < static_cast<uint64_t>(msg->width) * msg->point_step ||
            msg->data.size() < static_cast<uint64_t>(msg->row_step) * msg->height ||
            msg->width / downsample_scale_ == 0 || msg->height / downsample_scale_ <= 1) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "Expected a valid organized cloud; check reorganizer width/height and downsample_scale");
            return;
        }
        std::array<uint32_t, 3> offsets{};
        size_t axis = 0;
        for (const auto *name : {"x", "y", "z"}) {
            const auto field = std::find_if(msg->fields.begin(), msg->fields.end(),
                [name](const auto &f) { return f.name == name; });
            if (field == msg->fields.end() || field->datatype != sensor_msgs::msg::PointField::FLOAT32 ||
                field->count != 1 || static_cast<uint64_t>(field->offset) + 4 > msg->point_step) {
                RCLCPP_WARN(get_logger(), "Input must have FLOAT32 x/y/z fields");
                return;
            }
            offsets[axis++] = field->offset;
        }
        auto start = Clock::now();
        width_ = msg->width / downsample_scale_;
        height_ = msg->height / downsample_scale_;
        t.samples = detection::sample(*msg, offsets, downsample_scale_,
            {float(min_x_cutoff_), float(max_x_cutoff_), float(min_y_cutoff_), float(max_y_cutoff_),
             float(min_z_cutoff_), float(max_z_cutoff_)}, cloud_->points, pixels_);
        cloud_->width = cloud_->size();
        cloud_->height = 1;
        cloud_->is_dense = true;
        t.roi = cloud_->size();
        t.filter = ms(start);
        publishOrganized(pub_filtered_pointcloud_, msg->header);

        start = Clock::now();
        if (active_remove_floor_) groundFilter();
        t.floor = ms(start);
        t.remaining = cloud_->size();
        publishOrganized(pub_ground_filtered_pointcloud_, msg->header);

        if (metric_front_) {
            if (pub_front_edge_pointcloud_->get_subscription_count()) {
                pcl_PointCloud edge;
                detection::frontEdge(cloud_->points, pixels_, width_, edge);
                publishCloud(pub_front_edge_pointcloud_, edge, msg->header);
            }
            processFront(msg->header, t);
            return;
        }

        pcl_PointCloud::Ptr min_z_points(new pcl_PointCloud);
        detection::frontEdge(cloud_->points, pixels_, width_, *min_z_points);
        publishCloud(pub_front_edge_pointcloud_, *min_z_points, msg->header);

        if (min_z_points->size() >= 4)
        {
            /* get Z position of the pallet, z calculate from depth of cluster*/
            pcl::CentroidPoint<pcl::PointXYZ> center_point;

            for (int i = 0; i < min_z_points->size(); i ++)
            {
                center_point.add(min_z_points->at(i));
            }

            pcl::PointXYZ center_pointxyz;
            center_point.get(center_pointxyz);

            pallet_pose_.header.frame_id = msg->header.frame_id;
            pallet_pose_.pose.position.z = center_pointxyz.z;

            /* get yaw angle of the pallet */
            double vector_pallet_x, vector_pallet_z;
            int index0 = min_z_points->size()/2 - min_z_points->size()/4 ;
            int index1 = min_z_points->size()/2 + min_z_points->size()/4 ;
            vector_pallet_x = min_z_points->at(index1).x - min_z_points->at(index0).x;
            vector_pallet_z = min_z_points->at(index1).z - min_z_points->at(index0).z;
            // vector_pallet_x = min_z_points->at(min_z_points->size()-1).x - min_z_points->at(0).x;
            // vector_pallet_z = min_z_points->at(min_z_points->size()-1).z - min_z_points->at(0).z;

            double vector_length = sqrt(vector_pallet_x*vector_pallet_x + vector_pallet_z*vector_pallet_z);
            if (vector_length < 1e-9) return;
            pallet_yaw_angle_ = acos(std::clamp(vector_pallet_z/vector_length, -1.0, 1.0));
            pallet_yaw_angle_ = pallet_yaw_angle_ - M_PI;
            // RCLCPP_DEBUG(get_logger(), "pallet angle: %f", pallet_yaw_angle_*180/M_PI);
            tf2::Quaternion pallet_quaternion;
            pallet_quaternion.setRPY(0, pallet_yaw_angle_, 0);
            pallet_quaternion = pallet_quaternion.normalize();

            geometry_msgs::msg::Quaternion pallet_final_quaternion;
            tf2::convert(pallet_quaternion, pallet_final_quaternion);
            pallet_pose_.pose.orientation = pallet_final_quaternion;

            publishOrganized(pub_pallet_pointcloud_, msg->header);
            start = Clock::now();
            const bool found = makeMask(msg->header);
            t.segment = ms(start);
            if (found)
            {
                start = Clock::now();
                cv::morphologyEx(source_img_, source_img_, cv::MORPH_OPEN, cv::Mat());
                double matching_score;

                tm_quality_ = templateMatchingPallet(source_img_, templ_img_, result_img_, matching_score, pallet_point_xy_);
                t.match = ms(start);
                if (tm_quality_)
                {
                    pallet_pose_.pose.position.x = pallet_point_xy_.x;
                    pallet_pose_.pose.position.y = pallet_point_xy_.y;
                    pallet_pose_.pose.position.z += 0.5;

                    // The original target frame equals the input frame: no TF lookup needed.
                    pallet_pose_.header = msg->header;
                    pallet_pose_output_ = pallet_pose_;
                    have_pose_ = true;
                    pub_pallet_pose_->publish(pallet_pose_output_);
                }
                else RCLCPP_DEBUG(get_logger(), "Pallet pose is noisy");

                // Do not construct a quaternion from an uninitialized pose on first miss.
                if (!have_pose_) return;
                Eigen::Vector3d pose_measured;
                Eigen::Matrix3d cov_measured;
                cov_measured.setIdentity();
                cov_measured = 0.015*cov_measured;

                tf2::Quaternion q(
                    pallet_pose_output_.pose.orientation.x,
                    pallet_pose_output_.pose.orientation.y,
                    pallet_pose_output_.pose.orientation.z,
                    pallet_pose_output_.pose.orientation.w);
                tf2::Matrix3x3 m(q);
                double roll, pitch, yaw;
                m.getRPY(roll, pitch, yaw);

                pose_measured.x() = pallet_pose_output_.pose.position.x;
                pose_measured.y() = pallet_pose_output_.pose.position.y; // take z for cal
                pose_measured.z() = yaw;

                kalmanFilter(tracking_pose_, tracking_cov_, pose_measured, cov_measured, tm_quality_);

                geometry_msgs::msg::PoseWithCovarianceStamped pallet_pose_kalman;
                pallet_pose_kalman.header = msg->header;
                pallet_pose_kalman.pose.pose.position.x = tracking_pose_.x();
                pallet_pose_kalman.pose.pose.position.y = tracking_pose_.y();
                pallet_pose_kalman.pose.pose.position.z = pallet_pose_output_.pose.position.z;

                tf2::Quaternion pallet_quaternion_kalman;
                pallet_quaternion_kalman.setRPY(0, tracking_pose_.z(), 0);
                pallet_quaternion_kalman = pallet_quaternion_kalman.normalize();

                geometry_msgs::msg::Quaternion pallet_quaternion_kalman_geo;
                tf2::convert(pallet_quaternion_kalman, pallet_quaternion_kalman_geo);
                pallet_pose_kalman.pose.pose.orientation = pallet_quaternion_kalman_geo;

                pallet_pose_kalman.pose.covariance.at(0) = tracking_cov_(0,0);
                pallet_pose_kalman.pose.covariance.at(7) = 0.1;
                pallet_pose_kalman.pose.covariance.at(14) = tracking_cov_(1,1);
                pallet_pose_kalman.pose.covariance.at(21) = 0;
                pallet_pose_kalman.pose.covariance.at(28) = tracking_cov_(2,2);
                pallet_pose_kalman.pose.covariance.at(35) = 0;

                pub_pallet_pose_kalman_->publish(pallet_pose_kalman);
            }
            else RCLCPP_DEBUG(get_logger(), "No segment!");
        }
        else RCLCPP_DEBUG(get_logger(), "Non Target");

        pallet_pose_gt_.header.frame_id = msg->header.frame_id;
        pallet_pose_gt_.header.stamp = msg->header.stamp;

        pallet_pose_gt_.pose.position.x = pallet_gt_x_;
        pallet_pose_gt_.pose.position.y = pallet_gt_y_;
        pallet_pose_gt_.pose.position.z = 0;

        tf2::Quaternion gt_orientation;
        gt_orientation.setRPY(0, 0, pallet_gt_yaw_);
        pallet_pose_gt_.pose.orientation = tf2::toMsg(gt_orientation);
        pub_pallet_gt_->publish(pallet_pose_gt_);


    }

    template<typename PointT>
    void publishCloud(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &publisher,
                      const pcl::PointCloud<PointT> &cloud, const std_msgs::msg::Header &header)
    {
        if (!publisher->get_subscription_count()) return;
        sensor_msgs::msg::PointCloud2 message;
        pcl::toROSMsg(cloud, message);
        message.header = header;
        publisher->publish(message);
    }

    rcl_interfaces::msg::SetParametersResult validateParameters(
        const std::vector<rclcpp::Parameter> &updates)
    {
        auto value = [this, &updates](const std::string &name) {
            auto p = get_parameter(name);
            for (const auto &update : updates) if (update.get_name() == name) p = update;
            return p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER ?
                static_cast<double>(p.as_int()) : p.as_double();
        };
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = false;
        try {
            for (const auto &update : updates) {
                if (metric_front_ && update.get_name() == "active_segment" && update.as_bool())
                    throw std::invalid_argument("m120 uses metric plane segmentation, not region growing");
                if (update.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE &&
                    !std::isfinite(update.as_double()))
                    throw std::invalid_argument("Numeric parameters must be finite");
            }
            for (const auto *axis : {"x", "y", "z"}) {
                if (!(value(std::string("min_") + axis + "_cutoff") <
                      value(std::string("max_") + axis + "_cutoff")))
                    throw std::invalid_argument("Cutoff minimum must be less than maximum");
            }
            for (const auto *name : {"downsample_scale", "min_cluster_size", "max_cluster_size",
                    "neighbor_number", "k_search", "floor_distance_thresh", "scale_par",
                    "min_scale", "max_scale", "measure_noise", "normal_smoothing_size",
                    "max_depth_change_factor"}) {
                if (!std::isfinite(value(name)) || value(name) <= 0)
                    throw std::invalid_argument(std::string(name) + " must be positive and finite");
            }
            if (metric_front_ && (value("thres") < 0 || value("thres") > 1))
                throw std::invalid_argument("m120 thres must be in [0, 1]");
            if (value("min_cluster_size") > value("max_cluster_size") ||
                value("min_scale") > value("max_scale"))
                throw std::invalid_argument("Minimum must not exceed maximum");
            if (value("match_method") < 0 || value("match_method") > 5)
                throw std::invalid_argument("match_method must be 0..5");
            for (const auto *name : {"process_noise", "change_thres", "scale_change_rate_",
                                    "smooth_thresh", "curvature_thres"})
                if (!std::isfinite(value(name)) || value(name) < 0)
                    throw std::invalid_argument(std::string(name) + " must be nonnegative and finite");
            result.successful = true;
        } catch (const std::exception &e) { result.reason = e.what(); }
        return result;
    }

    void updateParameters(const std::vector<rclcpp::Parameter> &parameters)
    {
        for (const auto &p : parameters) {
            if (p.get_name() == "min_x_cutoff") min_x_cutoff_ = p.get_value<double>();
            if (p.get_name() == "max_x_cutoff") max_x_cutoff_ = p.get_value<double>();
            if (p.get_name() == "min_y_cutoff") min_y_cutoff_ = p.get_value<double>();
            if (p.get_name() == "max_y_cutoff") max_y_cutoff_ = p.get_value<double>();
            if (p.get_name() == "min_z_cutoff") min_z_cutoff_ = p.get_value<double>();
            if (p.get_name() == "max_z_cutoff") max_z_cutoff_ = p.get_value<double>();
            if (p.get_name() == "downsample_scale") downsample_scale_ = p.get_value<int>();
            if (p.get_name() == "active_remove_floor") active_remove_floor_ = p.get_value<bool>();
            if (p.get_name() == "floor_distance_thresh") floor_distance_thresh_ = p.get_value<double>();
            if (p.get_name() == "active_segment") active_segment_ = p.get_value<bool>();
            if (p.get_name() == "opencv_show") opencv_show_ = p.get_value<bool>();
            if (p.get_name() == "min_cluster_size") min_cluster_size_ = p.get_value<int>();
            if (p.get_name() == "max_cluster_size") max_cluster_size_ = p.get_value<int>();
            if (p.get_name() == "neighbor_number") neighbor_number_ = p.get_value<int>();
            if (p.get_name() == "curvature_thres") curvature_thres_ = p.get_value<double>();
            if (p.get_name() == "smooth_thresh") smooth_thresh_ = p.get_value<double>();
            if (p.get_name() == "k_search") k_search_ = p.get_value<int>();
            if (p.get_name() == "normal_estimation_method") normal_estimation_method_ = p.get_value<int>();
            if (p.get_name() == "border_policy_ignore") border_policy_ignore_ = p.get_value<bool>();
            if (p.get_name() == "publish_normal") publish_normal_ = p.get_value<bool>();
            if (p.get_name() == "normal_smoothing_size") normal_smoothing_size_ = p.get_value<double>();
            if (p.get_name() == "max_depth_change_factor") max_depth_change_factor_ = p.get_value<double>();
            if (p.get_name() == "depth_dependent_smoothing") depth_dependent_smoothing_ = p.get_value<bool>();
            if (p.get_name() == "match_method") match_method_ = p.get_value<int>();
            if (p.get_name() == "template_matching_show") template_matching_show_ = p.get_value<bool>();
            if (p.get_name() == "scale_par") scale_par_ = p.get_value<double>();
            if (p.get_name() == "min_scale") min_scale_ = p.get_value<double>();
            if (p.get_name() == "max_scale") max_scale_ = p.get_value<double>();
            if (p.get_name() == "manual_scale") manual_scale_ = p.get_value<bool>();
            if (p.get_name() == "thres") thres_ = p.get_value<double>();
            if (p.get_name() == "change_thres") change_thres_ = p.get_value<double>();
            if (p.get_name() == "scale_change_rate_") scale_change_rate_ = p.get_value<double>();
            if (p.get_name() == "process_noise") process_noise_ = p.get_value<double>();
            if (p.get_name() == "measure_noise") measure_noise_ = p.get_value<double>();
            if (p.get_name() == "pallet_gt_x") pallet_gt_x_ = p.get_value<double>();
            if (p.get_name() == "pallet_gt_y") pallet_gt_y_ = p.get_value<double>();
            if (p.get_name() == "pallet_gt_yaw") pallet_gt_yaw_ = p.get_value<double>();
        }
    }

    ~PalletDetection() {}
};


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    try {
        rclcpp::spin(std::make_shared<PalletDetection>());
    } catch (const std::exception &e) {
        RCLCPP_FATAL(rclcpp::get_logger("pallet_detection"), "%s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
