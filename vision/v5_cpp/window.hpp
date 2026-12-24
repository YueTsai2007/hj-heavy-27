#pragma once
#include "station.hpp"
#include <deque>
#include <set>

namespace v5 {

struct Result {
    Pose pose;
    int slots = 0, samples = 0, frames = 0, tracks = 0;
    bool refined = false;
};

// Causal optimization in distorted image coordinates. The Station must outlive this object.
class Window {
    struct Sample { cv::Point3d q, tangent; int slot; };
    struct Edge { int index; cv::Point2d normal, target; };
    struct Flow { int index; cv::Point2d delta; };
    struct Frame {
        Pose seed, pose;
        Pixels anchor;
        std::vector<Edge> edges;
        std::vector<Flow> flow;
        int slots = 0;
    };
    const Station& model;
    Camera camera;
    std::vector<Sample> samples;
    std::vector<cv::Point3d> xyz;
    std::deque<Frame> frames;
    cv::Mat previous;
    bool crop_flow;
    std::deque<cv::Point2d> centers;
    int measure(Frame&, const cv::Mat& gray, int exclude, const cv::Mat& hud_mask,
                std::set<int>* verified_slots = nullptr) const;
    void track(Frame&, const cv::Mat& gray) const;
    bool optimize();
public:
    Window(const Station&, const Camera&, bool crop_flow=false);
    void reset();
    std::set<int> measure_slots(const cv::Mat& gray, const Pose& seed,
                                const cv::Mat& hud_mask = cv::Mat()) const;
    Result step(const cv::Mat& gray, const Pose& seed, int exclude = 0,
                const cv::Mat& hud_mask = cv::Mat(), int max_window = 5,
                int min_slots = 3, int min_samples = 26);
};

}  // namespace v5
