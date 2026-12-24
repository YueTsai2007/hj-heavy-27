#include "roi_refiner.hpp"
#include "ort_utils.hpp"
#include "utils.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace v5 {

namespace {

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline cv::Point2d map_pt(const cv::Point2d& p, const cv::Matx23d& M) {
    return {M(0, 0) * p.x + M(0, 1) * p.y + M(0, 2),
            M(1, 0) * p.x + M(1, 1) * p.y + M(1, 2)};
}

}  // namespace

ROIRefiner::ROIRefiner(const std::filesystem::path& model, int threads, const std::string& ep) {
    Ort::SessionOptions options;
    ep_name = configure_ort_options(options, threads, ep);
    session = Ort::Session(env, model.c_str(), options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
        throw std::runtime_error("ROIRefiner expects one input and one output");
    Ort::AllocatorWithDefaultOptions alloc;
    input_name = session.GetInputNameAllocated(0, alloc).get();
    output_name = session.GetOutputNameAllocated(0, alloc).get();
    auto in_type = session.GetInputTypeInfo(0);
    auto out_type = session.GetOutputTypeInfo(0);
    auto in_info = in_type.GetTensorTypeAndShapeInfo();
    auto out_info = out_type.GetTensorTypeAndShapeInfo();
    auto s = in_info.GetShape();
    auto t = out_info.GetShape();
    if (in_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        s.size() != 4 || s[0] != 1 || s[1] != 3 || s[2] != ROI_SIZE || s[3] != ROI_SIZE ||
        t.size() != 4 || t[0] != 1 || t[1] != 14 || t[2] != OUT_SIZE || t[3] != OUT_SIZE) {
        throw std::runtime_error("ROIRefiner expects float [1,3,192,192] -> [1,14,48,48]");
    }
    buffer.resize(size_t(3) * ROI_SIZE * ROI_SIZE);
    constexpr float stride = float(ROI_SIZE) / float(OUT_SIZE);
    for (int y = 0; y < OUT_SIZE; ++y) {
        for (int x = 0; x < OUT_SIZE; ++x) {
            coords_px[y * OUT_SIZE + x] = {(x + 0.5f) * stride - 0.5f, (y + 0.5f) * stride - 0.5f};
        }
    }
}

void ROIRefiner::compute_transform(const Pixels& seed_pts, double scale_factor,
                                   cv::Matx23d& M, cv::Matx23d& M_inv, double& side) {
    cv::Point2d center(0.0, 0.0);
    if (seed_pts.size() >= 7) {
        center = seed_pts[6];
    } else {
        for (int i = 0; i < 6; ++i) center += seed_pts[i];
        center *= (1.0 / 6.0);
    }
    double xmin = seed_pts[0].x, xmax = seed_pts[0].x;
    double ymin = seed_pts[0].y, ymax = seed_pts[0].y;
    for (int i = 1; i < 6; ++i) {
        xmin = std::min(xmin, seed_pts[i].x);
        xmax = std::max(xmax, seed_pts[i].x);
        ymin = std::min(ymin, seed_pts[i].y);
        ymax = std::max(ymax, seed_pts[i].y);
    }
    const double span_x = xmax - xmin;
    const double span_y = ymax - ymin;
    const double span_diag = cv::norm(seed_pts[3] - seed_pts[0]);
    const double span = std::max({span_x, span_y * 0.92, span_diag * 0.95, 24.0});
    side = scale_factor * span;
    const double s = double(ROI_SIZE) / side;
    const double tx = ROI_SIZE * 0.5 - 0.5 - s * center.x;
    const double ty = ROI_SIZE * 0.5 - 0.5 - s * center.y;
    M = cv::Matx23d(s, 0.0, tx, 0.0, s, ty);
    cv::invertAffineTransform(M, M_inv);
}

Pixels ROIRefiner::decode_dsnt(const float* kp_logits, float local_radius_px) const {
    constexpr int N = OUT_SIZE * OUT_SIZE;
    Pixels out(7);
    std::array<float, N> buf;
    for (int k = 0; k < 7; ++k) {
        const float* ch = kp_logits + k * N;
        int peak_idx = 0;
        float peak_val = ch[0];
        for (int i = 1; i < N; ++i) {
            if (ch[i] > peak_val) {
                peak_val = ch[i];
                peak_idx = i;
            }
        }
        const cv::Point2f peak_xy = coords_px[peak_idx];
        const float r2 = local_radius_px * local_radius_px;
        float max_masked = -1e9f;
        for (int i = 0; i < N; ++i) {
            float dx = coords_px[i].x - peak_xy.x;
            float dy = coords_px[i].y - peak_xy.y;
            float v = (dx * dx + dy * dy <= r2) ? ch[i] : -1e4f;
            buf[i] = v;
            if (v > max_masked) max_masked = v;
        }
        double sum_w = 0.0, sum_x = 0.0, sum_y = 0.0;
        for (int i = 0; i < N; ++i) {
            double w = std::exp(double(buf[i] - max_masked));
            sum_w += w;
            sum_x += w * coords_px[i].x;
            sum_y += w * coords_px[i].y;
        }
        out[k] = (sum_w > 0.0) ? cv::Point2d(sum_x / sum_w, sum_y / sum_w) : cv::Point2d(peak_xy.x, peak_xy.y);
    }
    return out;
}

std::vector<float> ROIRefiner::run_raw(const cv::Mat& roi_bgr, Pixels& kp_roi_out) {
    CV_Assert(roi_bgr.type() == CV_8UC3 && roi_bgr.rows == ROI_SIZE && roi_bgr.cols == ROI_SIZE);
    constexpr int plane = ROI_SIZE * ROI_SIZE;
    constexpr float inv255 = 1.0f / 255.0f;
    // CRITICAL: ROIRefinerNet was trained on BGR channel order normalized to [-0.5, 0.5].
    float* c0 = buffer.data();
    float* c1 = c0 + plane;
    float* c2 = c1 + plane;
    for (int y = 0; y < ROI_SIZE; ++y) {
        const auto* row = roi_bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < ROI_SIZE; ++x) {
            const int idx = y * ROI_SIZE + x;
            c0[idx] = row[x][0] * inv255 - 0.5f;
            c1[idx] = row[x][1] * inv255 - 0.5f;
            c2[idx] = row[x][2] * inv255 - 0.5f;
        }
    }
    std::array<int64_t, 4> dims{1, 3, ROI_SIZE, ROI_SIZE};
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor_in = Ort::Value::CreateTensor<float>(cpu, buffer.data(), buffer.size(), dims.data(), 4);
    const char *in = input_name.c_str(), *out = output_name.c_str();
    auto outputs = session.Run(Ort::RunOptions{nullptr}, &in, &tensor_in, 1, &out, 1);
    const float* raw = outputs[0].GetTensorData<float>();
    constexpr size_t total = size_t(14) * OUT_SIZE * OUT_SIZE;
    std::vector<float> logits(raw, raw + total);
    kp_roi_out = decode_dsnt(logits.data() + 7 * OUT_SIZE * OUT_SIZE, 34.0f);
    return logits;
}

ROIPrediction ROIRefiner::predict(const cv::Mat& image_bgr, const Pixels& coarse_pts,
                                  const Station& station, bool mask_hud,
                                  double scale_factor, const cv::Mat& full_hud_mask) {
    ROIPrediction pred;
    if (coarse_pts.size() != 7 || image_bgr.empty()) return pred;

    compute_transform(coarse_pts, scale_factor, pred.M_img_to_roi, pred.M_roi_to_img, pred.side_px);
    cv::Mat roi_bgr;
    cv::warpAffine(image_bgr, roi_bgr, pred.M_img_to_roi, {ROI_SIZE, ROI_SIZE},
                   cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    if (mask_hud) {
        cv::Mat strokes;
        if (!full_hud_mask.empty() && full_hud_mask.size() == image_bgr.size()) {
            cv::warpAffine(full_hud_mask, strokes, pred.M_img_to_roi, {ROI_SIZE, ROI_SIZE},
                           cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
        } else {
            strokes = hud_cyan_mask(roi_bgr);
        }
        if (cv::countNonZero(strokes) > 0) {
            cv::Mat clean;
            cv::inpaint(roi_bgr, strokes, clean, 2.0, cv::INPAINT_TELEA);
            roi_bgr = std::move(clean);
        }
    }

    auto logits = run_raw(roi_bgr, pred.keypoints_roi);
    pred.keypoints_img.reserve(7);
    for (const auto& p : pred.keypoints_roi) {
        pred.keypoints_img.push_back(map_pt(p, pred.M_roi_to_img));
    }

    constexpr double stride = double(ROI_SIZE) / double(OUT_SIZE);
    cv::Matx33d G(stride, 0.0, 0.5 * stride - 0.5,
                  0.0, stride, 0.5 * stride - 0.5,
                  0.0, 0.0, 1.0);
    cv::Matx33d M_inv_h(pred.M_roi_to_img(0, 0), pred.M_roi_to_img(0, 1), pred.M_roi_to_img(0, 2),
                        pred.M_roi_to_img(1, 0), pred.M_roi_to_img(1, 1), pred.M_roi_to_img(1, 2),
                        0.0, 0.0, 1.0);
    cv::Matx33d M_g2i_h = M_inv_h * G;
    pred.M_grid_to_img = cv::Matx23d(M_g2i_h(0, 0), M_g2i_h(0, 1), M_g2i_h(0, 2),
                                     M_g2i_h(1, 0), M_g2i_h(1, 1), M_g2i_h(1, 2));

    constexpr int N = OUT_SIZE * OUT_SIZE;
    for (int s = 0; s < 6; ++s) {
        pred.slot_probs[s] = cv::Mat(OUT_SIZE, OUT_SIZE, CV_32FC1);
        float peak = 0.0f;
        const float* src = logits.data() + s * N;
        float* dst = pred.slot_probs[s].ptr<float>();
        for (int i = 0; i < N; ++i) {
            float p = sigmoidf(src[i]);
            dst[i] = p;
            if (p > peak) peak = p;
        }
        if (peak < 0.30f) continue;
        const float thr = std::max(0.30f, 0.5f * peak);
        cv::Mat hi = pred.slot_probs[s] >= thr;
        cv::Mat labels, stats, centroids;
        int n_lbl = cv::connectedComponentsWithStats(hi, labels, stats, centroids);
        if (n_lbl <= 1) continue;
        int best_lbl = 1;
        int best_area = stats.at<int>(1, cv::CC_STAT_AREA);
        for (int li = 2; li < n_lbl; ++li) {
            int area = stats.at<int>(li, cv::CC_STAT_AREA);
            if (area > best_area) {
                best_area = area;
                best_lbl = li;
            }
        }
        if (best_area < 2) continue;
        double wsum = 0.0, sx = 0.0, sy = 0.0;
        for (int y = 0; y < OUT_SIZE; ++y) {
            const int* lr = labels.ptr<int>(y);
            const float* pr = pred.slot_probs[s].ptr<float>(y);
            for (int x = 0; x < OUT_SIZE; ++x) {
                if (lr[x] == best_lbl) {
                    double w = pr[x];
                    wsum += w;
                    sx += w * x;
                    sy += w * y;
                }
            }
        }
        if (wsum < 1e-4) continue;
        cv::Point2d c_img = map_pt({sx / wsum, sy / wsum}, pred.M_grid_to_img);
        double conf = std::clamp(double(peak) * std::min(1.0, double(best_area) / 6.0), 0.0, 1.0);
        pred.inlays[s + 1] = InlayCenter{s + 1, c_img, conf, double(best_area)};
    }

    pred.hex_prob = cv::Mat(OUT_SIZE, OUT_SIZE, CV_32FC1);
    const float* hsrc = logits.data() + 6 * N;
    float* hdst = pred.hex_prob.ptr<float>();
    for (int i = 0; i < N; ++i) hdst[i] = sigmoidf(hsrc[i]);

    // Validate decoded 7 keypoints via planar homography, scale/shift gate, and hex-mask consistency.
    Pixels fit;
    const double cw = std::max(20.0, hex_span_x(coarse_pts));
    if (fit_planar_hex7(pred.keypoints_img, station.keys, fit)) {
        const double fw = hex_span_x(fit);
        const double ratio = fw / cw;
        const double shift = cv::norm(fit[6] - coarse_pts[6]);
        cv::Point2d c_grid = (pred.keypoints_roi[6] + cv::Point2d(0.5, 0.5)) * (1.0 / stride) - cv::Point2d(0.5, 0.5);
        int gx = std::clamp(int(std::lround(c_grid.x)), 0, OUT_SIZE - 1);
        int gy = std::clamp(int(std::lround(c_grid.y)), 0, OUT_SIZE - 1);
        const bool mask_ok = pred.hex_prob.at<float>(gy, gx) >= 0.30f;
        if (ratio > 0.82 && ratio < 1.18 && shift < 0.28 * cw && mask_ok) {
            pred.validated_points = std::move(fit);
            pred.kp_valid = true;
        }
    }
    return pred;
}

}  // namespace v5
