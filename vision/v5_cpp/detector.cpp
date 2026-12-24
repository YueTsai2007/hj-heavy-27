#include "detector.hpp"
#include "ort_utils.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace v5 {

Detector::Detector(const std::filesystem::path& model, int threads, const std::string& ep) {
    Ort::SessionOptions options;
    ep_name = configure_ort_options(options, threads, ep);
    session = Ort::Session(env, model.c_str(), options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
        throw std::runtime_error("Expected one image input and one raw pose output");
    Ort::AllocatorWithDefaultOptions alloc;
    input = session.GetInputNameAllocated(0, alloc).get();
    output = session.GetOutputNameAllocated(0, alloc).get();
    auto in = session.GetInputTypeInfo(0), out = session.GetOutputTypeInfo(0);
    auto x = in.GetTensorTypeAndShapeInfo(), y = out.GetTensorTypeAndShapeInfo();
    auto s = x.GetShape(), t = y.GetShape();
    if (x.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        y.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        s.size() != 4 || s[0] != 1 || s[1] != 3 || s[2] != s[3] || s[2] < 128 || s[2] > 2048 ||
        t.size() != 3 || t[0] != 1 || t[1] != 26 || t[2] <= 0)
        throw std::runtime_error("Expected float [1,3,S,S] -> [1,26,N] pre-NMS");
    size = int(s[2]);
    buffer.resize(size_t(3) * size * size);
}

Letterbox Detector::compute_letterbox(cv::Rect roi, int size) {
    const double scale = double(size) / std::max(roi.width, roi.height);
    const cv::Size dst(std::max(1, cvRound(roi.width * scale)), std::max(1, cvRound(roi.height * scale)));
    const cv::Point pad_i((size - dst.width) / 2, (size - dst.height) / 2);
    const cv::Point2d pad(double(pad_i.x), double(pad_i.y));
    // Invert letterbox accurately: image_xy = (model_xy - pad) / scale + roi.tl() = model_xy / scale + origin.
    const cv::Point2d origin(double(roi.x) - pad.x / scale, double(roi.y) - pad.y / scale);
    return {scale, pad, origin, dst};
}

std::vector<Detection> Detector::decode(const float* data, size_t count, float threshold,
                                        double scale, cv::Point2d origin) {
    std::vector<Detection> hits;
    for (size_t i = 0; i < count; ++i) {
        double conf = data[4 * count + i];
        if (!(conf >= threshold && conf <= 1.0)) continue;
        Detection hit{{}, conf};
        for (int k = 0; k < 7; ++k) {
            auto p = data + (5 + 3 * k) * count + i;
            if (!std::isfinite(p[0]) || !std::isfinite(p[count]) || !(p[2 * count] >= .25f)) break;
            hit.points.emplace_back(p[0] / scale + origin.x, p[count] / scale + origin.y);
        }
        if (hit.points.size() == 7) hits.push_back(std::move(hit));
    }
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    // Suppress duplicate predictions of the same face before geometry checks.
    std::vector<Detection> result;
    for (auto& h : hits) {
        double radius = .35 * cv::norm(h.points[3] - h.points[0]);
        if (std::none_of(result.begin(), result.end(), [&](const auto& r) {
                return cv::norm(r.points[6] - h.points[6]) < radius;
            }))
            result.push_back(std::move(h));
        if (result.size() == 5) break;
    }
    return result;
}

std::vector<Detection> Detector::run(const cv::Mat& image, cv::Rect roi, float threshold) {
    const Letterbox lb = compute_letterbox(roi, size);
    const cv::Point pad_i(int(std::lround(lb.pad.x)), int(std::lround(lb.pad.y)));
    cv::Mat padded(size, size, CV_8UC3, cv::Scalar::all(114));
    cv::resize(image(roi), padded(cv::Rect(pad_i, lb.dst)), lb.dst);
    const int plane = size * size;
    float* dst_r = buffer.data();
    float* dst_g = dst_r + plane;
    float* dst_b = dst_g + plane;
    const uchar* src = padded.ptr<uchar>();
    constexpr float inv255 = 1.0f / 255.0f;
    for (int i = 0; i < plane; ++i) {
        const uchar* px = src + 3 * i;
        dst_r[i] = px[2] * inv255;
        dst_g[i] = px[1] * inv255;
        dst_b[i] = px[0] * inv255;
    }
    std::array<int64_t, 4> dims{1, 3, size, size};
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto x = Ort::Value::CreateTensor<float>(cpu, buffer.data(), buffer.size(), dims.data(), 4);
    const char *in = input.c_str(), *out = output.c_str();
    auto y = session.Run(Ort::RunOptions{nullptr}, &in, &x, 1, &out, 1);
    return decode(y[0].GetTensorData<float>(),
                  size_t(y[0].GetTensorTypeAndShapeInfo().GetShape()[2]),
                  threshold, lb.scale, lb.origin);
}

}  // namespace v5
