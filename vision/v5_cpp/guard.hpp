#pragma once
#include "station.hpp"
#include <map>
#include <set>
#include <string>

namespace v5 {

// Return inlay slot IDs (1..6) whose contour centroid falls in the expected radial/tangent sector
// relative to the projected front hexagon (port of vision/v5/guard.py).
std::set<int> supported_slots(const Pixels& points,
                              const std::map<int, Pixels>& contours);

// Overload accepting high-confidence ROIRefiner inlay centers when motion blur breaks contours.
std::set<int> supported_slots_from_centers(const Pixels& points,
                                           const std::map<int, InlayCenter>& inlays,
                                           double min_conf = 0.50);

struct GateDecision {
    bool confirmed = false;
    std::string reason{"disabled"};
    int slots = 0;
    int window_limit = 0;
};

class EvidenceGate {
    Pixels last;
    int weak = 0;
public:
    void reset();
    GateDecision check(bool observed, bool confirmed_in,
                       const Pixels& points,
                       const std::set<int>& hits);
    GateDecision check(bool observed, bool confirmed_in,
                       const Pixels& points,
                       const std::map<int, Pixels>& contours);
};

}  // namespace v5
