#pragma once
#include "station.hpp"
#include <map>
#include <optional>

namespace v5 {

// Extract a complete bright trapezoidal inlay polygon near seed (port of vision/v4/support.py trace_inlay).
Pixels trace_inlay(const cv::Mat& bgr, cv::Point2d seed, cv::Point2d tangent, double span,
                   const cv::Mat& hud_mask = cv::Mat());

// Extract visible inlay contours (slots 1..6) using either projected CAD centers or optional ROIRefiner centers.
std::map<int, Pixels> extract_inlay_contours(const cv::Mat& bgr, const Station& station,
                                             const Camera& cam, const Pose& pose,
                                             const cv::Mat& hud_mask = cv::Mat(),
                                             const std::map<int, InlayCenter>* hints = nullptr);

// Refine 6-DoF pose from >=4 resolved inlay contours using analytic shoelace centroid & sqrt(area) Jacobians
// (port of vision/v4/support.py fit_contour_pose + vision/v4/refiner.py _silhouette_system).
std::optional<Pose> fit_contour_pose(const Station& station, const Camera& cam,
                                     const std::map<int, Pixels>& contours,
                                     const Pose& init, double span);

// Disambiguate both IPPE planar pose branches using observed non-coplanar 3D inlays (z ~= -28.2 mm).
std::optional<Pose> solve_with_inlays(const Station& station, const Camera& cam,
                                      const Pixels& hex7,
                                      const std::map<int, InlayCenter>& inlays,
                                      std::optional<Pose> previous = {});

}  // namespace v5
