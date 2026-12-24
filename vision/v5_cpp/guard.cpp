#include "guard.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cmath>

namespace v5 {

namespace {
constexpr int kSlotEdge[6] = {1, 2, 3, 4, 5, 0};

bool in_slot_sector(const Pixels& p, int slot, const cv::Point2d& pt) {
    if (slot < 1 || slot > 6) return false;
    const int j = kSlotEdge[slot - 1];
    const cv::Point2d center = p[6];
    const cv::Point2d a = p[j], b = p[(j + 1) % 6];
    const cv::Point2d r_vec = (a + b) * 0.5 - center;
    const cv::Point2d t_vec = b - a;
    const double det = r_vec.x * t_vec.y - r_vec.y * t_vec.x;
    if (std::abs(det) < 1.0) return false;
    const cv::Point2d d = pt - center;
    const double radial = (d.x * t_vec.y - d.y * t_vec.x) / det;
    const double along = (r_vec.x * d.y - r_vec.y * d.x) / det;
    return radial > 1.0 && radial < 1.95 && std::abs(along) < 0.52;
}
}  // namespace

std::set<int> supported_slots(const Pixels& points,
                              const std::map<int, Pixels>& contours) {
    std::set<int> hits;
    if (points.size() != 7) return hits;
    for (const auto& p : points)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return hits;
    for (const auto& [slot, poly] : contours) {
        if (poly.size() < 3) continue;
        cv::Point2d mean(0.0, 0.0);
        for (const auto& v : poly) mean += v;
        mean *= (1.0 / double(poly.size()));
        if (in_slot_sector(points, slot, mean)) hits.insert(slot);
    }
    return hits;
}

std::set<int> supported_slots_from_centers(const Pixels& points,
                                           const std::map<int, InlayCenter>& inlays,
                                           double min_conf) {
    std::set<int> hits;
    if (points.size() != 7) return hits;
    for (const auto& p : points)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return hits;
    for (const auto& [slot, ob] : inlays) {
        if (ob.conf >= min_conf && in_slot_sector(points, slot, ob.uv)) hits.insert(slot);
    }
    return hits;
}

void EvidenceGate::reset() {
    last.clear();
    weak = 0;
}

GateDecision EvidenceGate::check(bool observed, bool confirmed_in,
                                 const Pixels& points,
                                 const std::set<int>& hits) {
    if (!observed || !confirmed_in) {
        reset();
        return {false, "unconfirmed", 0, 0};
    }
    const int count = int(hits.size());
    if (count == 0) {
        reset();
        return {false, "no_support", 0, 0};
    }
    double motion = 0.0;
    if (last.size() == 7) {
        const double span = std::max(24.0, hex_span_x(last));
        motion = std::max(cv::norm(points[6] - last[6]) / span,
                          std::abs(hex_span_x(points) / span - 1.0));
    }
    if (count == 1) {
        if (last.size() != 7 || motion > 0.12 || weak >= 3) {
            reset();
            return {false, "weak", 1, 0};
        }
        ++weak;
    } else {
        weak = 0;
    }
    last = points;
    const int limit = (motion > 0.15) ? 1 : ((motion > 0.06 || count < 3) ? 3 : 5);
    return {true, weak > 0 ? "hold" : "supported", count, limit};
}

GateDecision EvidenceGate::check(bool observed, bool confirmed_in,
                                 const Pixels& points,
                                 const std::map<int, Pixels>& contours) {
    return check(observed, confirmed_in, points, supported_slots(points, contours));
}

}  // namespace v5
