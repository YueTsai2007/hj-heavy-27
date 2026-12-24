#include "stabilizer.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace v5 {

Stabilizer::Stabilizer(const Station& station, const Camera& cam) : model(station), camera(cam) {}

void Stabilizer::reset() {
    prev_gray.release();
    last_pose.reset();
    last_pts.clear();
    gap = 0;
}

bool Stabilizer::estimate_motion(const cv::Mat& previous, const cv::Mat& current, const Pixels& pts,
                                 cv::Point2d& dst_center, double& scale, double& roll, int& inliers) const {
    if (pts.size() != 7 || previous.size() != current.size()) return false;
    const cv::Point2d c = pts[6];
    const double span = cv::norm(pts[3] - pts[0]);
    if (span < 32.0) return false;

    const int w = previous.cols, h = previous.rows;
    const int x0 = std::max(0, int(std::floor(c.x - 1.28 * span)));
    const int y0 = std::max(0, int(std::floor(c.y - 1.28 * span)));
    const int x1 = std::min(w, int(std::ceil(c.x + 1.28 * span)));
    const int y1 = std::min(h, int(std::ceil(c.y + 1.28 * span)));
    if (x1 - x0 < 32 || y1 - y0 < 32) return false;

    const cv::Rect box(x0, y0, x1 - x0, y1 - y0);
    cv::Mat p_roi = previous(box), c_roi = current(box);
    const cv::Point2d c_loc(c.x - x0, c.y - y0);

    cv::Mat mask = cv::Mat::zeros(p_roi.size(), CV_8UC1);
    auto fill_scaled = [&](double radius, uchar val) {
        std::vector<cv::Point> poly;
        poly.reserve(6);
        for (int i = 0; i < 6; ++i) {
            cv::Point2d q = c_loc + radius * (cv::Point2d(pts[i].x - x0, pts[i].y - y0) - c_loc);
            poly.emplace_back(int(std::lround(q.x)), int(std::lround(q.y)));
        }
        cv::fillConvexPoly(mask, poly, cv::Scalar(val));
    };
    fill_scaled(1.68, 255);
    fill_scaled(0.75, 0);

    std::vector<cv::Point2f> a;
    cv::goodFeaturesToTrack(p_roi, a, 64, 0.012, std::max(4.0, span * 0.055), mask);
    if (a.size() < 8) return false;

    std::vector<cv::Point2f> b, back;
    std::vector<uchar> ok, rev;
    std::vector<float> err, tmp;
    cv::calcOpticalFlowPyrLK(p_roi, c_roi, a, b, ok, err, {21, 21}, 2);
    cv::calcOpticalFlowPyrLK(c_roi, p_roi, b, back, rev, tmp, {21, 21}, 2);

    std::vector<cv::Point2f> ga, gb;
    ga.reserve(a.size());
    gb.reserve(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (ok[i] && rev[i] && err[i] < 22.0f && cv::norm(a[i] - back[i]) < 1.0 &&
            b[i].x >= 0 && b[i].y >= 0 && b[i].x < p_roi.cols && b[i].y < p_roi.rows) {
            ga.push_back(a[i]);
            gb.push_back(b[i]);
        }
    }
    if (ga.size() < 8) return false;

    cv::Mat inl_mask;
    cv::Mat M = cv::estimateAffinePartial2D(ga, gb, inl_mask, cv::RANSAC, std::max(1.4, 0.009 * span));
    if (M.empty()) return false;
    int n_inl = 0;
    float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
    for (size_t i = 0; i < ga.size(); ++i) {
        if (inl_mask.at<uchar>(int(i))) {
            ++n_inl;
            min_x = std::min(min_x, ga[i].x);
            max_x = std::max(max_x, ga[i].x);
            min_y = std::min(min_y, ga[i].y);
            max_y = std::max(max_y, ga[i].y);
        }
    }
    if (n_inl < std::max(8, int(0.6 * ga.size()))) return false;
    if (std::min(max_x - min_x, max_y - min_y) < 0.48 * span) return false;

    const double m00 = M.at<double>(0, 0), m01 = M.at<double>(0, 1), m02 = M.at<double>(0, 2);
    const double m10 = M.at<double>(1, 0), m11 = M.at<double>(1, 1), m12 = M.at<double>(1, 2);
    scale = std::hypot(m00, m10);
    const cv::Point2d dst_loc(m00 * c_loc.x + m01 * c_loc.y + m02,
                              m10 * c_loc.x + m11 * c_loc.y + m12);
    if (!(scale > 0.86 && scale < 1.16) || cv::norm(dst_loc - c_loc) > 0.38 * span) return false;
    dst_center = cv::Point2d(dst_loc.x + x0, dst_loc.y + y0);
    roll = std::atan2(m10, m00);
    inliers = n_inl;
    return true;
}

StabilizerOutput Stabilizer::update(const cv::Mat& gray, bool measured, const std::string& state,
                                    std::optional<Pose>& pose_io) {
    StabilizerOutput out;
    if ((!measured || !pose_io.has_value()) &&
        (!last_pose.has_value() || gap >= 3 ||
         (state != "COAST" && state != "RECOVER" && state != "INIT"))) {
        reset();
        return out;
    }

    Pose x = pose_io.value_or(Pose{});
    if (last_pose.has_value() && !prev_gray.empty()) {
        cv::Point2d uv;
        double s = 1.0, roll = 0.0;
        int sup = 0;
        const bool ok = estimate_motion(prev_gray, gray, last_pts, uv, s, roll, sup);
        if (!ok && (!measured || !pose_io.has_value())) {
            reset();
            return out;
        }
        if (ok) {
            const cv::Point2d delta = uv - last_pts[6];
            if (gap == 0 && sup >= 10) out.displacement = delta;
            const double dmag = std::max(0.001, cv::norm(delta));
            uv -= delta * std::min(0.14, 1.2 / dmag);

            std::vector<cv::Point2d> src_uv = {uv}, ray_uv;
            cv::undistortPoints(src_uv, ray_uv, camera.K, camera.distortion);
            const cv::Vec3d t_pred = cv::Vec3d(ray_uv[0].x, ray_uv[0].y, 1.0) * (last_pose->t[2] / s);
            cv::Matx33d R_roll, R_old;
            cv::Rodrigues(cv::Vec3d(0.0, 0.0, roll), R_roll);
            cv::Rodrigues(last_pose->r, R_old);
            cv::Matx33d R_pred = R_roll * R_old;
            out.support = sup;

            if (!measured || !pose_io.has_value()) {
                ++gap;
                cv::Vec3d r_pred;
                cv::Rodrigues(R_pred, r_pred);
                Pose pred{t_pred, r_pred, last_pose->rms};
                out.prediction = pred;
                gray.copyTo(prev_gray);
                last_pose = pred;
                last_pts = model.project(camera, pred);
                return out;
            }

            const double span = std::max(24.0, cv::norm(last_pts[3] - last_pts[0]));
            const Pixels px_x = model.project(camera, x);
            const double err = cv::norm(px_x[6] - uv) / span;
            cv::Matx33d R_x;
            cv::Rodrigues(x.r, R_x);
            cv::Vec3d angle;
            cv::Rodrigues(R_x * R_pred.t(), angle);

            if (err < 0.09 && std::abs(x.t[2] / t_pred[2] - 1.0) < 0.12 && cv::norm(angle) < 0.48) {
                const double gain = std::clamp(0.19 + 5.0 * err + 0.13 * gap, 0.19, 0.92);
                cv::Matx33d R_step;
                cv::Rodrigues(gain * angle, R_step);
                cv::Vec3d r_new;
                cv::Rodrigues(R_step * R_pred, r_new);

                cv::Vec3d trans = t_pred + gain * (x.t - t_pred);
                const double weight = std::clamp(0.48 + 12.0 * std::abs(x.t[2] / last_pose->t[2] - 1.0), 0.48, 1.0);
                const double depth = weight * x.t[2] + (1.0 - weight) * (0.82 * last_pose->t[2] + 0.18 * t_pred[2]);
                x.t = trans * (depth / trans[2]);
                x.r = r_new;
                pose_io = x;
                out.stabilized = true;
            }
        }
    }

    gap = 0;
    gray.copyTo(prev_gray);
    last_pose = x;
    last_pts = model.project(camera, x);
    return out;
}

}  // namespace v5
