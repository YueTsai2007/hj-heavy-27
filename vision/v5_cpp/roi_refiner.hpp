#pragma once
#include "station.hpp"
#include <onnxruntime_cxx_api.h>
#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace v5 {

struct ROIPrediction {
    Pixels keypoints_img;
    Pixels keypoints_roi;
    Pixels validated_points;
    bool kp_valid = false;
    std::map<int, InlayCenter> inlays;
    cv::Mat inlay_probs_48;  // CV_32FC1 not used; vector of 6 CV_32FC1 (48x48)
    std::array<cv::Mat, 6> slot_probs;
    cv::Mat hex_prob;  // 48x48 CV_32FC1
    cv::Matx23d M_img_to_roi;
    cv::Matx23d M_roi_to_img;
    cv::Matx23d M_grid_to_img;
    double side_px = 0.0;
};

class ROIRefiner {
    static constexpr int ROI_SIZE = 192;
    static constexpr int OUT_SIZE = 48;
    static constexpr double DEFAULT_SCALE_FACTOR = 2.75;

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "roi_refiner"};
    Ort::Session session{nullptr};
    std::string input_name, output_name, ep_name{"cpu"};
    std::vector<float> buffer;
    std::array<cv::Point2f, OUT_SIZE * OUT_SIZE> coords_px;

    Pixels decode_dsnt(const float* kp_logits, float local_radius_px) const;
    static void compute_transform(const Pixels& seed_pts, double scale_factor,
                                  cv::Matx23d& M, cv::Matx23d& M_inv, double& side);
public:
    explicit ROIRefiner(const std::filesystem::path& model, int threads = 1, const std::string& ep = "cpu");
    const std::string& active_ep() const { return ep_name; }

    // Raw tensor inference on an already-cropped 192x192 BGR patch (for PyTorch parity unit tests).
    // Returns flat 14*48*48 float logits and decoded 7 keypoints in ROI coordinates.
    std::vector<float> run_raw(const cv::Mat& roi_bgr, Pixels& kp_roi_out);

    // Full similarity-crop + optional HUD inpaint + inference + validation pipeline.
    ROIPrediction predict(const cv::Mat& image_bgr, const Pixels& coarse_pts,
                          const Station& station, bool mask_hud = false,
                          double scale_factor = DEFAULT_SCALE_FACTOR,
                          const cv::Mat& full_hud_mask = cv::Mat());
};

}  // namespace v5
