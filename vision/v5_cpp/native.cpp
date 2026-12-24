#include <fstream>
#include "detector.hpp"
#include "utils.hpp"
#include "window.hpp"
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <string>

using namespace v5;

static cv::Rect crop(cv::Size im, cv::Point2d center, double side) {
    int n = std::clamp(cvRound(side), std::min(76, std::min(im.width, im.height)), std::min(im.width, im.height));
    return {std::clamp(cvRound(center.x - n * .5), 0, im.width - n),
            std::clamp(cvRound(center.y - n * .5), 0, im.height - n), n, n};
}

static void test() {
    // 1. Exposure-invariant contrast checks (HUD ring rejected, dark & bright accepted).
    cv::Mat patch = cv::Mat::zeros(100, 100, CV_8UC3);
    cv::circle(patch, {50, 50}, 25, {40, 200, 210}, 1);
    CV_Assert(!verify_station_contrast(patch, {49.5, 49.5}, 50));

    // Dark camera: inside=12, lights=42 (delta=30, rejected by old hardcoded 55/60).
    cv::Mat dark_patch(100, 100, CV_8UC3, cv::Scalar(12, 12, 12));
    for (int x : {18, 50, 82}) cv::rectangle(dark_patch, {x - 7, x == 50 ? 12 : 27, 14, 10}, {42, 42, 42}, -1);
    CV_Assert(verify_station_contrast(dark_patch, {49.5, 49.5}, 50));

    // Bright camera: inside=120, lights=185.
    cv::Mat bright_patch(100, 100, CV_8UC3, cv::Scalar(120, 120, 120));
    for (int x : {18, 50, 82}) cv::rectangle(bright_patch, {x - 7, x == 50 ? 12 : 27, 14, 10}, {185, 185, 185}, -1);
    CV_Assert(verify_station_contrast(bright_patch, {49.5, 49.5}, 50));

    // 2. HUD stroke mask preserves compact cyan-tinted lights, masks long HUD strokes.
    cv::Mat hud_img(200, 200, CV_8UC3, cv::Scalar(15, 15, 15));
    cv::line(hud_img, {40, 10}, {40, 180}, {220, 220, 20}, 2);  // long vertical HUD stroke
    cv::rectangle(hud_img, {120, 100, 24, 12}, {220, 220, 180}, -1);  // white-cyan inlay
    cv::Mat hmask = hud_cyan_mask(hud_img);
    CV_Assert(hmask.at<uchar>(90, 40) > 0);
    CV_Assert(hmask.at<uchar>(106, 132) == 0);

    // 3. Non-square full-frame letterbox round-trip check (1280x592 -> 320x320).
    cv::Rect full_roi(0, 0, 1280, 592);
    Letterbox lb = Detector::compute_letterbox(full_roi, 320);
    cv::Point2d true_pt(640.0, 296.0);
    cv::Point2d model_pt = (true_pt - cv::Point2d(full_roi.tl())) * lb.scale + lb.pad;
    float raw_ns[26]{};
    raw_ns[4] = 0.9f;
    for (int k = 0; k < 7; ++k) {
        raw_ns[5 + 3 * k] = float(model_pt.x + (k < 6 ? 15.0 * std::cos(k) : 0.0));
        raw_ns[6 + 3 * k] = float(model_pt.y + (k < 6 ? 15.0 * std::sin(k) : 0.0));
        raw_ns[7 + 3 * k] = 0.95f;
    }
    auto dec_ns = Detector::decode(raw_ns, 1, 0.5f, lb.scale, lb.origin);
    CV_Assert(dec_ns.size() == 1);
    CV_Assert(std::abs(dec_ns[0].points[6].x - true_pt.x) < 1e-4);
    CV_Assert(std::abs(dec_ns[0].points[6].y - true_pt.y) < 1e-4);

    // 4. Original decode + crop sanity checks.
    float raw[52]{};
    raw[8] = .8f;
    for (int i = 0; i < 7; ++i) {
        raw[10 + i * 6] = 20 + 2 * i;
        raw[12 + i * 6] = 40 + 4 * i;
        raw[14 + i * 6] = .9f;
    }
    auto v = Detector::decode(raw, 2, .4f, 2.0, {2, -5});
    CV_Assert(v.size() == 1 && v[0].points[6] == cv::Point2d(18, 27));
    raw[14] = 0;
    CV_Assert(Detector::decode(raw, 2, .4f, 2.0, {2, -5}).empty());
    CV_Assert(crop({960, 448}, {940, 420}, 200) == cv::Rect(760, 248, 200, 200));

    // 5. Dark-exposure inlay edge measurement inside Window::step.
    Station st(std::string(V5_SOURCE_DIR) + "/../v4/station_geometry.json");
    Camera cam{{900, 0, 320, 0, 900, 240, 0, 0, 1}, {}};
    Pose pose{{0, 0, 900}, {3.1415926535, 0, 0}, 0};
    cv::Mat dark_im(480, 640, CV_8UC1, cv::Scalar(10));
    auto polys = st.contours(cam, pose);
    for (const auto& poly : polys) {
        std::vector<cv::Point> pts;
        for (const auto& p : poly) pts.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::fillConvexPoly(dark_im, pts, cv::Scalar(34));  // peak=34 < old hardcoded 48!
    }
    Window win(st, cam);
    auto r_dark = win.step(dark_im, pose, 0, cv::Mat(), 5, 2, 14);
    CV_Assert(r_dark.slots >= 3 && r_dark.refined);

    // Mask out all pixels -> Window must reject.
    cv::Mat all_hud(480, 640, CV_8UC1, cv::Scalar(255));
    auto r_hud = win.step(dark_im, pose, 0, all_hud, 5, 2, 14);
    CV_Assert(r_hud.slots == 0 && !r_hud.refined);
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        test();
        return 0;
    }
    if (argc < 5) throw std::runtime_error("v5_native geometry.json station.onnx video.mp4 camera.txt|--approx [--mask-hud] [--threads N] [--ep cpu|cuda|tensorrt]");
    bool mask_hud = false;
    int threads = 1;
    std::string ep = "cpu";
    for (int i = 5; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mask-hud") mask_hud = true;
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--ep" && i + 1 < argc) ep = argv[++i];
        else throw std::runtime_error("Unknown option: " + arg);
    }

    cv::setNumThreads(1);
    Station station(argv[1]);
    Detector net(argv[2], threads, ep);
    cv::VideoCapture cap(argv[3]);
    cv::Mat image, gray;
    if (!cap.read(image)) throw std::runtime_error("Cannot read video");
    const int w = image.cols, h = image.rows;
    const bool approx = std::string(argv[4]) == "--approx";
    Camera c{{.9 * w, 0, .5 * w, 0, .9 * w, .5 * h, 0, 0, 1}, {}};
    if (!approx) {
        std::ifstream file(argv[4]);
        int width, height;
        if (!(file >> width >> height >> c.K(0, 0) >> c.K(1, 1) >> c.K(0, 2) >> c.K(1, 2)) ||
            width != w || height != h || c.K(0, 0) <= 0 || c.K(1, 1) <= 0)
            throw std::runtime_error("Invalid calibration or image size mismatch");
        for (double& d : c.distortion.val)
            if (!(file >> d)) throw std::runtime_error("Invalid distortion");
    }
    Window win(station, c);
    std::optional<Pose> prev;
    Pixels prior;
    int frame = 0, miss = 0, search = 0;
    std::cout << std::setprecision(12);
    do {
        const auto start = std::chrono::steady_clock::now();
        const bool local = !prior.empty();
        const double span = local ? cv::norm(prior[3] - prior[0]) : 0;
        cv::Rect roi;
        if (local) {
            roi = crop(image.size(), prior[6], span * (miss == 0 ? 2.9 : miss % 2 ? 2.1 : 3.6));
        } else {
            constexpr double tiles[][3] = {
                {.5, .5, .46}, {.5, .5, 1.}, {.26, .48, .46}, {.74, .48, .46},
                {.5, .25, .46}, {.5, .75, .46}, {.30, .5, 1.}, {.70, .5, 1.},
                {.5, .5, .32}, {.5, .5, .68}, {.5, .5, 0.}};
            const auto& t = tiles[search++ % 11];
            roi = t[2] ? crop(image.size(), {w * t[0], h * t[1]}, h * t[2]) : cv::Rect(0, 0, w, h);
        }
        auto hits = net.run(image, roi, local ? .28f : .45f);
        auto detected = std::chrono::steady_clock::now();
        std::optional<Result> result;
        double score = 0;
        for (auto& hit : hits) {
            const auto& p = hit.points;
            double size = cv::norm(p[3] - p[0]);
            if (size < 20 || size > 1.5 * h || !p[6].inside(cv::Rect2d(0, 0, w, h))) continue;
            if (local && (cv::norm(p[6] - prior[6]) > .65 * span || size < .58 * span || size > 1.65 * span)) continue;
            if (!verify_station_contrast(image, p[6], size)) continue;
            auto pose = station.solve(c, p, prev);
            if (!pose) continue;
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
            cv::Mat hud = mask_hud ? hud_cyan_mask(image) : cv::Mat();
            const int min_slots = prev ? 2 : 3;
            const int min_samples = prev ? 14 : 26;
            auto r = win.step(gray, *pose, 0, hud, 5, min_slots, min_samples);
            if ((r.slots < 2 || r.samples < 14) && prev) {
                win.reset();
                auto alternative = *pose;
                alternative.r = prev->r;
                if (cv::norm(station.project(c, alternative), p) / std::sqrt(7.) < .07 * size)
                    r = win.step(gray, alternative, 0, hud, 5, 2, 14);
            }
            if (r.slots < min_slots || r.samples < min_samples) {
                win.reset();
                continue;
            }
            score = hit.score;
            result = r;
            prev = r.pose;
            prior = station.project(c, *prev);
            miss = 0;
            break;
        }
        if (!result) {
            win.reset();
            prev.reset();
            if (++miss >= 6) prior.clear();
        }
        const auto end = std::chrono::steady_clock::now();
        std::cout << frame++ << ' ' << std::chrono::duration<double, std::milli>(end - start).count()
                  << ' ' << std::chrono::duration<double, std::milli>(detected - start).count()
                  << ' ' << approx << ' ' << local << ' ' << hits.size() << ' ' << score;
        if (result) {
            std::cout << ' ' << result->slots << ' ' << result->frames;
            for (double v : prev->t.val) std::cout << ' ' << v;
            for (double v : prev->r.val) std::cout << ' ' << v;
        }
        std::cout << '\n';
    } while (cap.read(image));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
