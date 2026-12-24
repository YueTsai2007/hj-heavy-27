#include "utils.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace v5 {

namespace {

double percentile_int(std::vector<int>& values, double fraction) {
    if (values.empty()) return 0.0;
    const size_t idx = std::min(values.size() - 1, static_cast<size_t>(fraction * values.size()));
    auto mid = values.begin() + static_cast<std::ptrdiff_t>(idx);
    std::nth_element(values.begin(), mid, values.end());
    return static_cast<double>(*mid);
}

}  // namespace

cv::Mat hud_cyan_mask(const cv::Mat& bgr, int min_length) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return {};
    std::vector<cv::Mat> ch;
    cv::split(bgr, ch);
    cv::Mat min_bg, chroma;
    cv::min(ch[0], ch[1], min_bg);
    cv::subtract(min_bg, ch[2], chroma);
    cv::Mat raw = (chroma > 55) & (ch[1] > 110) & (ch[2] < 145);
    cv::Mat cyan;
    cv::dilate(raw, cyan, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
    cv::Mat broad, strokes;
    cv::morphologyEx(cyan, broad, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
    cv::subtract(cyan, broad, strokes);
    const int length = (min_length > 0)
        ? std::max(7, min_length | 1)
        : std::max(7, static_cast<int>(std::min(bgr.rows, bgr.cols) * 0.10) | 1);
    cv::Mat horiz, vert, out;
    cv::morphologyEx(strokes, horiz, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {length, 1}));
    cv::morphologyEx(strokes, vert, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {1, length}));
    cv::bitwise_or(horiz, vert, out);
    return out;
}

bool verify_station_contrast(const cv::Mat& bgr, cv::Point2d center, double span) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || !(span > 1.0) || !std::isfinite(center.x) || !std::isfinite(center.y))
        return false;
    const int side = std::max(24, cvRound(span * 2.0));
    cv::Mat patch, resized;
    cv::getRectSubPix(bgr, {side, side}, {static_cast<float>(center.x), static_cast<float>(center.y)}, patch);
    if (patch.empty()) return false;
    cv::resize(patch, resized, {100, 100}, 0, 0, cv::INTER_LINEAR);

    auto collect = [&](const cv::Rect& box, std::vector<int>& dst) {
        for (int y = box.y; y < box.br().y; ++y) {
            const auto* row = resized.ptr<cv::Vec3b>(y);
            for (int x = box.x; x < box.br().x; ++x) {
                const auto& p = row[x];
                dst.push_back(std::max({int(p[0]), int(p[1]), int(p[2])}));
            }
        }
    };

    std::vector<int> in_vals, top_vals, flank_vals;
    in_vals.reserve(28 * 26);
    top_vals.reserve(40 * 22);
    flank_vals.reserve(2 * 22 * 27);
    collect({36, 37, 28, 26}, in_vals);
    collect({30, 7, 40, 22}, top_vals);
    collect({10, 18, 22, 27}, flank_vals);
    collect({68, 18, 22, 27}, flank_vals);

    const double inside = percentile_int(in_vals, 0.45);
    if (inside > 205.0) return false;
    const double top = percentile_int(top_vals, 0.88);
    const double flank = percentile_int(flank_vals, 0.90);
    const double min_top_delta = std::max(18.0, 0.25 * inside);
    const double min_flank_delta = std::max(14.0, 0.18 * inside);
    return (top - inside >= min_top_delta) && (flank - inside >= min_flank_delta);
}

double hex_span_x(const Pixels& pts) {
    if (pts.size() < 6) return 0.0;
    double xmin = pts[0].x, xmax = pts[0].x;
    for (int i = 1; i < 6; ++i) {
        xmin = std::min(xmin, pts[i].x);
        xmax = std::max(xmax, pts[i].x);
    }
    return xmax - xmin;
}

bool is_valid_hex7(const Pixels& pts, const Pixels* ref) {
    if (pts.size() != 7) return false;
    for (const auto& p : pts)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    const double w = hex_span_x(pts);
    if (w < 18.0) return false;
    std::vector<cv::Point2f> hex;
    hex.reserve(6);
    for (int i = 0; i < 6; ++i) hex.emplace_back(float(pts[i].x), float(pts[i].y));
    if (!cv::isContourConvex(hex)) return false;
    if (cv::pointPolygonTest(hex, cv::Point2f(float(pts[6].x), float(pts[6].y)), false) < 0.0) return false;
    if (ref != nullptr && ref->size() == 7) {
        const double rw = std::max(20.0, hex_span_x(*ref));
        const double ratio = w / rw;
        if (!(ratio > 0.55 && ratio < 1.75)) return false;
        if (cv::norm(pts[6] - (*ref)[6]) > 0.55 * rw) return false;
    }
    return true;
}

bool fit_planar_hex7(const Pixels& pts, const std::vector<cv::Point3d>& keys, Pixels& out) {
    if (pts.size() != 7 || keys.size() != 7) return false;
    for (const auto& p : pts)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    const double w = hex_span_x(pts);
    if (w < 20.0) return false;
    std::vector<cv::Point2f> hex;
    hex.reserve(6);
    for (int i = 0; i < 6; ++i) hex.emplace_back(float(pts[i].x), float(pts[i].y));
    if (!cv::isContourConvex(hex)) return false;
    if (cv::pointPolygonTest(hex, cv::Point2f(float(pts[6].x), float(pts[6].y)), false) < 0.0) return false;
    std::vector<cv::Point2d> src;
    src.reserve(7);
    for (int i = 0; i < 7; ++i) src.emplace_back(keys[i].x, keys[i].y);
    cv::Mat H = cv::findHomography(src, pts);
    if (H.empty() || !cv::checkRange(H)) return false;
    Pixels proj;
    cv::perspectiveTransform(src, proj, H);
    double max_err = 0.0;
    for (int i = 0; i < 7; ++i) max_err = std::max(max_err, cv::norm(proj[i] - pts[i]));
    if (!(max_err <= 0.16 * w)) return false;
    out = std::move(proj);
    return true;
}

}  // namespace v5
