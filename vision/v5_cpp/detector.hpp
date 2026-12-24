#pragma once
#include "station.hpp"
#include <onnxruntime_cxx_api.h>
#include <filesystem>
#include <string>
#include <vector>

namespace v5 {

struct Detection {
    Pixels points;
    double score;
};

struct Letterbox {
    double scale;
    cv::Point2d pad;
    cv::Point2d origin;
    cv::Size dst;
};

class Detector {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "station"};
    Ort::Session session{nullptr};
    std::string input, output, ep_name{"cpu"};
    int size = 0;
    std::vector<float> buffer;
public:
    explicit Detector(const std::filesystem::path& model, int threads = 1, const std::string& ep = "cpu");
    int input_size() const { return size; }
    const std::string& active_ep() const { return ep_name; }
    static Letterbox compute_letterbox(cv::Rect roi, int size);
    std::vector<Detection> run(const cv::Mat& image, cv::Rect roi, float threshold);
    static std::vector<Detection> decode(const float* data, size_t count, float threshold,
                                         double scale, cv::Point2d origin);
};

}  // namespace v5
