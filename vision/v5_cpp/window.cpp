#include "window.hpp"
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>

namespace v5 {
using P = cv::Point2d;

Window::Window(const Station& m, const Camera& c, bool crop) : model(m), camera(c), xyz(m.keys), crop_flow(crop) {
    for (int s = 0; s < 6; ++s) {
        const auto& poly = m.inlays[s];
        for (size_t j = 0; j < poly.size(); ++j) {
            auto a = poly[j], v = poly[(j + 1) % poly.size()] - a;
            double length = cv::norm(v);
            if (length < 8) continue;
            int count = cvRound(length / 4);
            for (int k = 0; k < count; ++k) {
                auto q = a + v * (.1 + .8 * k / (count - 1));
                samples.push_back({q, v / length, s});
                xyz.push_back(q);
            }
        }
    }
}

void Window::reset() {
    frames.clear();
    centers.clear();
    previous.release();
}

static double intensity(const cv::Mat& im, P p) {
    int x = int(p.x), y = int(p.y);
    double u = p.x - x, v = p.y - y;
    auto a = im.ptr<uchar>(y) + x, b = im.ptr<uchar>(y + 1) + x;
    return (1 - v) * ((1 - u) * a[0] + u * a[1]) + v * ((1 - u) * b[0] + u * b[1]);
}

int Window::measure(Frame& f, const cv::Mat& gray, int exclude, const cv::Mat& hud_mask,
                    std::set<int>* verified_slots) const {
    cv::Matx33d R;
    cv::Rodrigues(f.seed.r, R);
    const auto eye = -(R.t() * f.seed.t);
    std::vector<cv::Point3d> points;
    points.reserve(samples.size() * 3);
    for (auto& s : samples) {
        points.push_back(s.q);
        points.push_back(s.q + s.tangent);
        points.emplace_back(model.centers[s.slot]);
    }
    Pixels uv;
    cv::projectPoints(points, f.seed.r, f.seed.t, camera.K, camera.distortion, uv);
    const bool use_hud = !hud_mask.empty() && hud_mask.size() == gray.size();
    std::array<std::vector<Edge>, 6> groups;
    for (size_t i = 0; i < samples.size(); ++i) {
        int id = samples[i].slot;
        auto view = eye - model.centers[id];
        if (exclude == id + 1 || view.dot(model.normals[id]) <= .16 * cv::norm(view)) continue;
        P p = uv[3 * i], t = uv[3 * i + 1] - p;
        if (!(p.x > 7 && p.y > 7 && p.x < gray.cols - 8 && p.y < gray.rows - 8 && cv::norm(t) > 1e-6)) continue;
        P n(-t.y, t.x);
        n *= ((uv[3 * i + 2] - p).dot(n) < 0 ? -1. : 1.) / cv::norm(t);
        double val[15], g[13], best = 0;
        int k = -1;
        for (int j = 0; j < 15; ++j) val[j] = intensity(gray, p + n * (j - 7));
        for (int j = 0; j < 13; ++j) {
            g[j] = (val[j + 2] - val[j]) * .5;
            double score = g[j] / (1. + (j - 6) * (j - 6) / 16.);
            if (j > 0 && j < 12 && score > best) {
                best = score;
                k = j;
            }
        }
        if (k < 0) continue;
        // Exposure-adaptive local contrast replacing hardcoded g<=10 || val<=48.
        double bg = val[0];
        for (int j = 1; j <= 5; ++j) bg = std::min(bg, val[j]);
        const double min_grad = std::max(6.0, 0.12 * std::max(20.0, bg));
        const double min_bright = bg + std::max(14.0, 0.22 * bg);
        if (g[k] <= min_grad || val[k + 2] <= min_bright || g[k] < g[k - 1] || g[k] < g[k + 1]) continue;
        double curvature = std::max(1e-5, 2 * g[k] - g[k - 1] - g[k + 1]);
        double d = k - 6 + std::clamp(.5 * (g[k + 1] - g[k - 1]) / curvature, -.5, .5);
        P target = p + n * d;
        if (use_hud) {
            int tx = int(std::lround(target.x)), ty = int(std::lround(target.y));
            if (tx >= 0 && tx < hud_mask.cols && ty >= 0 && ty < hud_mask.rows && hud_mask.at<uchar>(ty, tx) > 0)
                continue;
        }
        groups[id].push_back({int(i + 7), n, target});
    }
    int slots = 0;
    for (int id = 0; id < 6; ++id) {
        auto& group = groups[id];
        if (group.size() >= 6) {
            ++slots;
            if (verified_slots != nullptr) verified_slots->insert(id + 1);
            f.edges.insert(f.edges.end(), group.begin(), group.end());
        }
    }
    return slots;
}

std::set<int> Window::measure_slots(const cv::Mat& gray, const Pose& seed,
                                    const cv::Mat& hud_mask) const {
    std::set<int> out;
    if (gray.type() != CV_8UC1 || gray.empty() || seed.t[2] <= 0) return out;
    Frame f{seed, seed, {}, {}, {}, 0};
    measure(f, gray, 0, hud_mask, &out);
    return out;
}

void Window::track(Frame& f, const cv::Mat& gray) const {
    const auto& last = frames.back();
    Pixels uv;
    cv::projectPoints(xyz, last.pose.r, last.pose.t, camera.K, camera.distortion, uv);
    std::vector<cv::Point2f> a, b, back;
    std::vector<int> ids;
    for (size_t i = 0; i < last.edges.size(); i += 3) {
        int id = last.edges[i].index;
        ids.push_back(id);
        a.emplace_back(uv[id]);
    }
    if (a.size() < 8) return;
    std::vector<uchar> ok, reverse;
    std::vector<float> err, tmp;
    cv::Rect box(0,0,gray.cols,gray.rows);
    if (crop_flow) {
        // Keep pyramid sampling phase aligned with the full image.
        auto bounds=cv::boundingRect(a);
        int x=std::max(0, bounds.x-80)/4*4, y=std::max(0, bounds.y-80)/4*4;
        box &= cv::Rect(x,y,bounds.br().x+80-x,bounds.br().y+80-y);
        if (box.empty()) return;
        for (auto& pt:a) pt-=cv::Point2f(float(x),float(y));
    }
    cv::calcOpticalFlowPyrLK(previous(box), gray(box), a, b, ok, err, {17, 17}, 2);
    cv::calcOpticalFlowPyrLK(gray(box), previous(box), b, back, reverse, tmp, {17, 17}, 2);
    for (size_t i = 0; i < a.size(); ++i)
        if (ok[i] && reverse[i] && err[i] < 16 && cv::norm(back[i] - a[i]) < .8 &&
            b[i].inside(cv::Rect2f(0, 0, float(box.width), float(box.height))))
            f.flow.push_back({ids[i], P(b[i] - a[i])});
}

bool Window::optimize() {
    const int count = int(frames.size());
    for (int iter = 0; iter < 4; ++iter) {
        cv::Mat H = cv::Mat::zeros(count * 6, count * 6, CV_64F);
        cv::Mat g = cv::Mat::zeros(count * 6, 1, CV_64F);
        Pixels prior;
        cv::Mat priorJ;
        for (int i = 0; i < count; ++i) {
            auto& f = frames[i];
            Pixels uv;
            cv::Mat J;
            cv::projectPoints(xyz, f.pose.r, f.pose.t, camera.K, camera.distortion, uv, J);
            auto add = [&](int id, P dir, double r, double weight, bool pair = false) {
                double jac[12];
                int size = pair ? 12 : 6, start = 6 * i + 6 - size;
                auto fill = [&](const cv::Mat& mat, int offset, double sign) {
                    auto x = mat.ptr<double>(id * 2), y = mat.ptr<double>(id * 2 + 1);
                    for (int k = 0; k < 6; ++k) jac[offset + k] = sign * (x[k] * dir.x + y[k] * dir.y);
                };
                if (pair) fill(priorJ, 0, -1);
                fill(J, size - 6, 1);
                double w = weight / (1 + r * r * .25);
                for (int j = 0; j < size; ++j) {
                    auto h = H.ptr<double>(start + j) + start;
                    g.at<double>(start + j) += w * jac[j] * r;
                    for (int k = 0; k < size; ++k) h[k] += w * jac[j] * jac[k];
                }
            };
            for (auto& e : f.edges) add(e.index, e.normal, (uv[e.index] - e.target).dot(e.normal), 1);
            // Slightly stronger 7-pt anchor when only 2 inlay slots support the frame.
            const double anchor_w = (f.slots <= 2) ? 3.0 : 2.0;
            for (int k = 0; k < 7; ++k) {
                P r = uv[k] - f.anchor[k];
                add(k, {1, 0}, r.x, anchor_w);
                add(k, {0, 1}, r.y, anchor_w);
            }
            if (i) {
                for (auto& flow : f.flow) {
                    int k = flow.index;
                    auto r = uv[k] - prior[k] - flow.delta;
                    add(k, {1, 0}, r.x, 3, true);
                    add(k, {0, 1}, r.y, 3, true);
                }
            }
            double w = 1. / std::pow(.01 * f.seed.t[2], 2);
            H.at<double>(6 * i + 5, 6 * i + 5) += w;
            g.at<double>(6 * i + 5) += w * (f.pose.t[2] - f.seed.t[2]);
            prior.swap(uv);
            priorJ = J;
        }
        for (int k = 0; k < count * 6; ++k) H.at<double>(k, k) = H.at<double>(k, k) * 1.001 + 1e-8;
        cv::Mat step;
        if (!cv::solve(H, -g, step, cv::DECOMP_CHOLESKY) || !cv::checkRange(step)) return false;
        for (int i = 0; i < count; ++i) {
            auto& p = frames[i].pose;
            auto delta = step.ptr<double>() + 6 * i;
            cv::Vec3d dr(delta), dt(delta + 3);
            double gain = .06 / std::max(.06, cv::norm(dr));
            p.r += gain * dr;
            p.t += gain * dt;
            if (p.t[2] <= 0) return false;
        }
        if (cv::norm(step, cv::NORM_INF) < .001) break;
    }
    for (auto& f : frames) {
        auto p = model.project(camera, f.pose);
        if (!(cv::norm(p, f.anchor, cv::NORM_INF) < 4) ||
            std::abs(f.pose.t[2] / f.seed.t[2] - 1) > .04)
            return false;
        f.pose.rms = cv::norm(p, f.anchor) / std::sqrt(7.);
    }
    return true;
}

Result Window::step(const cv::Mat& gray, const Pose& seed, int exclude,
                    const cv::Mat& hud_mask, int max_window,
                    int min_slots, int min_samples) {
    CV_Assert(gray.type() == CV_8UC1 && !gray.empty() && seed.t[2] > 0);
    Result out{seed};
    Frame f{seed, seed, model.project(camera, seed), {}, {}, 0};
    out.slots = measure(f, gray, exclude, hud_mask);
    out.samples = int(f.edges.size());
    f.slots = out.slots;
    if (out.slots < min_slots || out.samples < min_samples) {
        reset();
        return out;
    }
    const int cap_len = std::max(1, max_window);
    if (!frames.empty()) {
        auto& a = frames.back().anchor;
        double span = std::max(24., cv::norm(a[3] - a[0]));
        double motion = std::max(cv::norm(a[6] - f.anchor[6]) / span,
                                 std::abs(cv::norm(f.anchor[3] - f.anchor[0]) / span - 1));
        if (motion > .15 || gray.size() != previous.size()) {
            reset();
        } else {
            track(f, gray);
            if (f.flow.size() < 8) {
                reset();
                f.flow.clear();
            }
            size_t limit = size_t(cap_len);
            if (motion > .06 || out.slots <= 3) limit = std::min(limit, size_t(3));
            while (frames.size() >= limit) frames.pop_front();
        }
    }
    out.tracks = int(f.flow.size());
    frames.push_back(std::move(f));
    if (!optimize()) {
        reset();
        return out;
    }
    gray.copyTo(previous);
    out.pose = frames.back().pose;
    // Damp only the reported translation. Do not feed damping into LK or the optimizer.
    cv::Mat jac;
    Pixels keys;
    cv::projectPoints(model.keys, out.pose.r, out.pose.t, camera.K, camera.distortion, keys, jac);
    if (centers.size() == 2) {
        P delta = 2 * centers[1] - centers[0] - keys[6];
        double magnitude = cv::norm(delta);
        if (magnitude < 30) {
            double gain = .35 / std::max(3.5, magnitude);
            cv::Matx22d A(jac.at<double>(12, 3), jac.at<double>(12, 4),
                          jac.at<double>(13, 3), jac.at<double>(13, 4));
            cv::Vec2d dt;
            if (cv::solve(A, cv::Vec2d(delta) * gain, dt)) {
                Pose candidate = out.pose;
                candidate.t += cv::Vec3d(dt[0], dt[1], 0);
                auto moved = model.project(camera, candidate);
                if (cv::norm(moved[6] - keys[6]) < .36 &&
                    cv::norm(moved, frames.back().anchor, cv::NORM_INF) < 4) {
                    keys.swap(moved);
                    candidate.rms = cv::norm(keys, frames.back().anchor) / std::sqrt(7.);
                    out.pose = candidate;
                }
            }
        }
        centers.pop_front();
    }
    centers.push_back(keys[6]);
    out.refined = true;
    out.frames = int(frames.size());
    return out;
}

}  // namespace v5
