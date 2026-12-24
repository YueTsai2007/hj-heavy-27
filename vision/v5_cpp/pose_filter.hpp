#pragma once
#include "station.hpp"

namespace v5 {
// Output-only alpha-beta filter. One step per decoded frame, camera-frame
// increments in mm/frame and radians/frame. Never predict through a miss.
class PoseFilter {
    std::optional<Pose> last;
    cv::Vec3d velocity{}, omega{};
    bool ready = false;

    static cv::Matx33d expR(cv::Vec3d r) {
        cv::Matx33d R;
        cv::Rodrigues(r, R);
        return R;
    }
    static cv::Vec3d logR(cv::Matx33d R) {
        cv::Vec3d r;
        cv::Rodrigues(R, r);
        return r;
    }
public:
    void reset() { *this = PoseFilter{}; }

    Pose step(const Pose& m, const Station& station, const Camera& camera) {
        if (!last) {
            last = m;
            return m;
        }
        const auto R = expR(m.r), prior = expR(last->r);
        const auto dt = m.t - last->t;
        const auto dr = logR(R * prior.t());
        if (!ready) {
            velocity = dt;
            omega = dr;
            ready = true;
            last = m;
            return m;
        }
        const auto et = dt - velocity;
        const auto er = logR(R * (expR(omega) * prior).t());
        Pose out = m;
        // Reject large innovations and geometrically ambiguous corrections.
        if (cv::norm(et) < 8 && cv::norm(er) < 0.05) {
            out.t -= 0.45 * et;
            out.r = logR(expR(-0.45 * er) * R);
            if (out.t[2] > 0 && cv::norm(station.project(camera, out),
                                         station.project(camera, m), cv::NORM_INF) <= 0.5) {
                velocity += 0.2 * et;
                omega += 0.2 * er;
                last = out;
                return out;
            }
        }
        reset();
        last = m;
        return m;
    }
};
}
