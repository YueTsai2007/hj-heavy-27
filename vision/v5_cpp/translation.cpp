#include "translation.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>

namespace v5 {

namespace {
double bilinear_gray(const cv::Mat& im, const cv::Point2d& p) {
    int x = int(p.x), y = int(p.y);
    double u = p.x - x, v = p.y - y;
    const uchar* a = im.ptr<uchar>(y) + x;
    const uchar* b = im.ptr<uchar>(y + 1) + x;
    return (1.0 - v) * ((1.0 - u) * a[0] + u * a[1]) + v * ((1.0 - u) * b[0] + u * b[1]);
}
}  // namespace

TranslationFit::TranslationFit(const Station& station, const Camera& cam) : model(station), camera(cam) {
    for (int s = 0; s < 6; ++s) {
        const auto& poly = station.inlays[s];
        for (size_t j = 0; j < poly.size(); ++j) {
            cv::Point3d a = poly[j], v = poly[(j + 1) % poly.size()] - a;
            double length = cv::norm(v);
            if (length < 8.0) continue;
            int count = std::max(2, cvRound(length / 4.0));
            for (int k = 0; k < count; ++k) {
                cv::Point3d q = a + v * (0.1 + 0.8 * k / double(count - 1));
                samples.push_back({q, v * (1.0 / length), s});
                sample_xyz.push_back(q);
            }
        }
    }
}

void TranslationFit::reset() {
    last_t.reset();
    last_step = {0.0, 0.0, 0.0};
    has_bias = false;
    centers.clear();
}

bool TranslationFit::update(const cv::Mat& gray, bool confirmed, std::optional<Pose>& pose_io,
                            const cv::Mat& hud_mask) {
    if (!confirmed || !pose_io.has_value() || gray.empty()) {
        reset();
        return false;
    }
    Pose pose = *pose_io;
    cv::Matx33d R;
    cv::Rodrigues(pose.r, R);
    const cv::Vec3d eye = -(R.t() * pose.t);

    std::vector<cv::Point3d> pts3;
    pts3.reserve(samples.size() * 3);
    for (const auto& s : samples) {
        pts3.push_back(s.q);
        pts3.push_back(s.q + s.tangent);
        pts3.emplace_back(model.centers[s.slot]);
    }
    Pixels uv;
    cv::projectPoints(pts3, pose.r, pose.t, camera.K, camera.distortion, uv);
    Pixels samp_uv;
    cv::Mat samp_J;
    cv::projectPoints(sample_xyz, pose.r, pose.t, camera.K, camera.distortion, samp_uv, samp_J);

    const bool use_hud = !hud_mask.empty() && hud_mask.size() == gray.size();
    struct Match { int slot; cv::Vec3d j; double d; };
    std::array<int, 6> counts{};
    std::vector<Match> matches;
    matches.reserve(samples.size());

    for (size_t i = 0; i < samples.size(); ++i) {
        const int sid = samples[i].slot;
        const cv::Vec3d view = eye - model.centers[sid];
        if (view.dot(model.normals[sid]) <= 0.16 * cv::norm(view)) continue;
        cv::Point2d p = uv[3 * i];
        cv::Point2d tan = uv[3 * i + 1] - p;
        double tn = cv::norm(tan);
        if (!(p.x > 7 && p.y > 7 && p.x < gray.cols - 8 && p.y < gray.rows - 8 && tn > 1e-6)) continue;
        cv::Point2d n(-tan.y, tan.x);
        n *= (((uv[3 * i + 2] - p).dot(n) < 0.0) ? -1.0 : 1.0) / tn;

        double val[15], g[13], best = 0.0;
        int k = -1;
        for (int j = 0; j < 15; ++j) val[j] = bilinear_gray(gray, p + n * double(j - 7));
        for (int j = 0; j < 13; ++j) {
            g[j] = (val[j + 2] - val[j]) * 0.5;
            double score = g[j] / (1.0 + (j - 6) * (j - 6) / 16.0);
            if (j > 0 && j < 12 && score > best) {
                best = score;
                k = j;
            }
        }
        if (k < 0) continue;
        // Exposure-adaptive local contrast matching M1 Window::measure.
        double bg = val[0];
        for (int j = 1; j <= 5; ++j) bg = std::min(bg, val[j]);
        const double min_grad = std::max(6.0, 0.12 * std::max(20.0, bg));
        const double min_bright = bg + std::max(14.0, 0.22 * bg);
        if (g[k] <= min_grad || val[k + 2] <= min_bright || g[k] < g[k - 1] || g[k] < g[k + 1]) continue;

        const double curv = std::max(1e-5, 2.0 * g[k] - g[k - 1] - g[k + 1]);
        const double d = (k - 6) + std::clamp(0.5 * (g[k + 1] - g[k - 1]) / curv, -0.5, 0.5);
        if (use_hud) {
            cv::Point2d tgt = p + n * d;
            int tx = int(std::lround(tgt.x)), ty = int(std::lround(tgt.y));
            if (tx >= 0 && tx < hud_mask.cols && ty >= 0 && ty < hud_mask.rows && hud_mask.at<uchar>(ty, tx) > 0)
                continue;
        }
        const double* jx = samp_J.ptr<double>(int(2 * i));
        const double* jy = samp_J.ptr<double>(int(2 * i + 1));
        cv::Vec3d jt(jx[3] * n.x + jy[3] * n.y,
                     jx[4] * n.x + jy[4] * n.y,
                     jx[5] * n.x + jy[5] * n.y);
        matches.push_back({sid, jt, d});
        ++counts[sid];
    }

    int good_slots = 0;
    for (int s = 0; s < 6; ++s) if (counts[s] >= 6) ++good_slots;
    std::vector<Match> use;
    use.reserve(matches.size());
    for (const auto& m : matches) if (counts[m.slot] >= 6) use.push_back(m);
    if (good_slots < 3 || use.size() < 26) {
        reset();
        return false;
    }

    Pixels kp;
    cv::Mat A_full;
    cv::projectPoints(model.keys, pose.r, pose.t, camera.K, camera.distortion, kp, A_full);
    cv::Matx33d prior(0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.001);
    for (int row = 0; row < 14; ++row) {
        const double* ar = A_full.ptr<double>(row);
        cv::Vec3d at(ar[3], ar[4], ar[5]);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                prior(a, b) += 0.7 * at[a] * at[b];
    }

    cv::Vec3d step(0.0, 0.0, 0.0);
    for (int iter = 0; iter < 4; ++iter) {
        cv::Matx33d H = prior;
        cv::Vec3d rhs(0.0, 0.0, 0.0);
        for (const auto& m : use) {
            const double r = (m.j.dot(step) - m.d) / 1.8;
            const double w = 1.0 / (1.0 + r * r);
            rhs += (w * m.d) * m.j;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    H(a, b) += w * m.j[a] * m.j[b];
        }
        cv::Vec3d next;
        if (!cv::solve(H, rhs, next, cv::DECOMP_CHOLESKY)) {
            reset();
            return false;
        }
        step = next;
    }

    double max_kp_shift = 0.0;
    for (int row = 0; row < 14; ++row) {
        const double* ar = A_full.ptr<double>(row);
        double shift = ar[3] * step[0] + ar[4] * step[1] + ar[5] * step[2];
        max_kp_shift = std::max(max_kp_shift, std::abs(shift));
    }
    if (max_kp_shift > 3.0 || std::abs(step[2]) > 0.035 * pose.t[2]) {
        reset();
        return false;
    }

    if (has_bias && last_t.has_value() && cv::norm(pose.t - *last_t) < 0.08 * pose.t[2]) {
        step = 0.65 * last_step + 0.35 * step;
    }
    last_t = pose.t;
    last_step = step;
    has_bias = true;

    double l1_after = 0.0, l1_before = 0.0;
    for (const auto& m : use) {
        l1_after += std::abs(m.j.dot(step) - m.d);
        l1_before += std::abs(m.d);
    }
    if (!(l1_after < l1_before)) {
        centers.clear();
        return false;
    }

    pose.t += step;
    Pixels moved;
    cv::Mat J_moved;
    cv::projectPoints(model.keys, pose.r, pose.t, camera.K, camera.distortion, moved, J_moved);
    if (centers.size() == 2) {
        cv::Point2d delta = 2.0 * centers[1] - centers[0] - moved[6];
        double mag = cv::norm(delta);
        if (mag < 30.0) {
            double damping = std::min(0.12, 0.6 / std::max(mag, 1e-6));
            cv::Matx22d Jc(J_moved.at<double>(12, 3), J_moved.at<double>(12, 4),
                           J_moved.at<double>(13, 3), J_moved.at<double>(13, 4));
            cv::Vec2d dt;
            if (std::abs(cv::determinant(Jc)) > 1e-6 && cv::solve(Jc, cv::Vec2d(delta.x, delta.y) * damping, dt)) {
                pose.t[0] += dt[0];
                pose.t[1] += dt[1];
                moved = model.project(camera, pose);
            }
        }
        centers.pop_front();
    }
    centers.push_back(moved[6]);
    pose_io = pose;
    return true;
}

}  // namespace v5
