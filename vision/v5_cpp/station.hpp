#pragma once
#include <opencv2/calib3d.hpp>
#include <array>
#include <optional>

namespace v5 {
using Pixels = std::vector<cv::Point2d>;
struct Camera {
    cv::Matx33d K;
    cv::Vec<double,5> distortion;
};
struct Pose {
    cv::Vec3d t, r; // camera frame, mm and Rodrigues radians
    double rms;
};
struct InlayCenter {
    int slot_id = 0;  // 1..6
    cv::Point2d uv;
    double conf = 0.0;
    double area = 0.0;
};
struct Station {
    std::vector<cv::Point3d> keys;
    std::array<std::vector<cv::Point3d>,6> inlays;
    std::array<cv::Vec3d,6> normals, centers;
    explicit Station(const std::string& path);
    Pixels project(const Camera&, const Pose&) const;
    std::array<Pixels,6> contours(const Camera&, const Pose&) const;
    std::optional<Pose> solve(const Camera&, const Pixels&,
                              std::optional<Pose> previous = {}) const;
};
}
