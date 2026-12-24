#pragma once
#include "station.hpp"
#include <onnxruntime_cxx_api.h>
#include <filesystem>

namespace v5 {
struct Detection {
    Pixels points;
    double score;
};
class Detector {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"station"};
    Ort::Session session{nullptr};
    std::string input, output;
    int size;
    std::vector<float> buffer;
public:
    explicit Detector(const std::filesystem::path& model);
    std::vector<Detection> run(const cv::Mat& image,cv::Rect roi,float threshold);
    static std::vector<Detection> decode(const float*,size_t,float,double,cv::Point);
};
}
