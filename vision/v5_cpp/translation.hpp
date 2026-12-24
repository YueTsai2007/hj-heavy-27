#pragma once
#include "station.hpp"
#include <deque>
#include <optional>
#include <vector>

namespace v5 {

// Fixed-rotation 3-DoF subpixel inlay translation refinement with bias smoothing
// and bounded center acceleration damping (port of vision/v5/translation.py).
class TranslationFit {
    struct Sample {
        cv::Point3d q, tangent;
        int slot;
    };
    const Station& model;
    Camera camera;
    std::vector<Sample> samples;
    std::vector<cv::Point3d> sample_xyz;
    std::optional<cv::Vec3d> last_t;
    cv::Vec3d last_step{0.0, 0.0, 0.0};
    bool has_bias = false;
    std::deque<cv::Point2d> centers;
public:
    TranslationFit(const Station& station, const Camera& cam);
    void reset();
    bool update(const cv::Mat& gray, bool confirmed, std::optional<Pose>& pose_io,
                const cv::Mat& hud_mask = cv::Mat());
};

}  // namespace v5
