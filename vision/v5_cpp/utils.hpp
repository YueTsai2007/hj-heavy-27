#pragma once
#include "station.hpp"
#include <opencv2/core.hpp>

namespace v5 {

// High-chroma cyan broadcast HUD stroke mask matching vision/v4/roi_net.py.
// Keeps only long horizontal/vertical strokes so cyan-lit white inlays are preserved.
cv::Mat hud_cyan_mask(const cv::Mat& bgr, int min_length = 0);

// Exposure-invariant relative-contrast verification matching vision/v4/detector.py.
// Rejects thin HUD rings and flat false positives across dark and bright cameras.
bool verify_station_contrast(const cv::Mat& bgr, cv::Point2d center, double span);

// Validate 7-keypoint ordering/convexity and project onto best-fit planar homography.
bool fit_planar_hex7(const Pixels& pts, const std::vector<cv::Point3d>& keys, Pixels& out);

// Horizontal span ptp(x) of the 6 outer hexagon corners.
double hex_span_x(const Pixels& pts);

// Check convex 6-corner polygon with center inside and valid scale/shift against optional ref.
bool is_valid_hex7(const Pixels& pts, const Pixels* ref = nullptr);

}  // namespace v5
