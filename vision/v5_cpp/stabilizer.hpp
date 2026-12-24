#pragma once
#include "station.hpp"
#include <optional>
#include <string>

namespace v5 {

struct StabilizerOutput {
    bool stabilized = false;
    std::optional<Pose> prediction;
    int support = 0;
    std::optional<cv::Point2d> displacement;
};

// Causal optical-flow motion compensation matching vision/v5/stabilizer.py.
class Stabilizer {
    const Station& model;
    Camera camera;
    cv::Mat prev_gray;
    std::optional<Pose> last_pose;
    Pixels last_pts;
    int gap = 0;

    bool estimate_motion(const cv::Mat& previous, const cv::Mat& current, const Pixels& pts,
                         cv::Point2d& dst_center, double& scale, double& roll, int& inliers) const;
public:
    Stabilizer(const Station& station, const Camera& cam);
    void reset();
    StabilizerOutput update(const cv::Mat& gray, bool measured, const std::string& state,
                            std::optional<Pose>& pose_io);
};

}  // namespace v5
