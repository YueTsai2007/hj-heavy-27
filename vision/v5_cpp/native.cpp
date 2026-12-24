#include "contour_output.hpp"
#include "search_budget.hpp"
#include "geometry_refiner.hpp"
#include "pose_ekf.hpp"
#include "pose_filter.hpp"
#include <fstream>
#include "contour_pose.hpp"
#include "detector.hpp"
#include "guard.hpp"
#include "roi_refiner.hpp"
#include "stabilizer.hpp"
#include "translation.hpp"
#include "utils.hpp"
#include "window.hpp"
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

using namespace v5;

static cv::Rect crop(cv::Size im, cv::Point2d center, double side) {
    int n = std::clamp(cvRound(side), std::min(76, std::min(im.width, im.height)), std::min(im.width, im.height));
    return {std::clamp(cvRound(center.x - n * .5), 0, im.width - n),
            std::clamp(cvRound(center.y - n * .5), 0, im.height - n), n, n};
}

static cv::Rect roi_bbox(cv::Size im, const Pixels& pts, double pad_mult = 1.75) {
    const double span = std::max(28.0, hex_span_x(pts));
    const int pad = int(std::ceil(pad_mult * span));
    const int cx = int(std::lround(pts[6].x)), cy = int(std::lround(pts[6].y));
    const int x0 = std::max(0, cx - pad), y0 = std::max(0, cy - pad);
    const int x1 = std::min(im.width, cx + pad), y1 = std::min(im.height, cy + pad);
    return {x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}

static void test() {
    // 1. Exposure-invariant contrast checks (HUD ring rejected, dark & bright accepted).
    cv::Mat patch = cv::Mat::zeros(100, 100, CV_8UC3);
    cv::circle(patch, {50, 50}, 25, {40, 200, 210}, 1);
    CV_Assert(!verify_station_contrast(patch, {49.5, 49.5}, 50));

    cv::Mat dark_patch(100, 100, CV_8UC3, cv::Scalar(12, 12, 12));
    for (int x : {18, 50, 82}) cv::rectangle(dark_patch, {x - 7, x == 50 ? 12 : 27, 14, 10}, {42, 42, 42}, -1);
    CV_Assert(verify_station_contrast(dark_patch, {49.5, 49.5}, 50));

    cv::Mat bright_patch(100, 100, CV_8UC3, cv::Scalar(120, 120, 120));
    for (int x : {18, 50, 82}) cv::rectangle(bright_patch, {x - 7, x == 50 ? 12 : 27, 14, 10}, {185, 185, 185}, -1);
    CV_Assert(verify_station_contrast(bright_patch, {49.5, 49.5}, 50));

    // 2. HUD stroke mask preserves compact cyan-tinted lights, masks long HUD strokes.
    cv::Mat hud_img(200, 200, CV_8UC3, cv::Scalar(15, 15, 15));
    cv::line(hud_img, {40, 10}, {40, 180}, {220, 220, 20}, 2);
    cv::rectangle(hud_img, {120, 100, 24, 12}, {220, 220, 180}, -1);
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
        cv::fillConvexPoly(dark_im, pts, cv::Scalar(34));
    }
    Window win(st, cam);
    auto r_dark = win.step(dark_im, pose, 0, cv::Mat(), 5, 2, 14);
    CV_Assert(r_dark.slots >= 3 && r_dark.refined);

    cv::Mat all_hud(480, 640, CV_8UC1, cv::Scalar(255));
    auto r_hud = win.step(dark_im, pose, 0, all_hud, 5, 2, 14);
    CV_Assert(r_hud.slots == 0 && !r_hud.refined);
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        test();
        return 0;
    }
    if (argc < 5) {
        throw std::runtime_error(
            "v5_native geometry.json station.onnx video.mp4 camera.txt|--approx "
            "[--roi roi_refiner.onnx] [--plus] [--mask-hud] [--no-stabilize|--pose-filter] [--no-translation] "
            "[--count-search] [--recover] [--ekf|--m4|--m5|--m6] [--threads N] [--ep cpu|cuda|tensorrt]");
    }
    ContourOutput contour_output;
    bool m6=false;
    bool m5 = false, count_search = false;
    GeometryRefiner geometry;
    bool filter_output = false, recover = false, ekf = false;
    bool mask_hud = false, use_plus = false, use_stab = true, use_trans = true;
    int threads = 1;
    std::string ep = "cpu", roi_path;
    for (int i = 5; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mask-hud") mask_hud = true;
        else if (arg == "--plus") use_plus = true;
        else if (arg == "--no-stabilize") use_stab = false;
        else if (arg == "--count-search") count_search = true;
        else if (arg == "--m6") m6 = m5 = ekf = recover = use_plus = true;
        else if (arg == "--m5") m5 = ekf = recover = use_plus = true;
        else if (arg == "--m4") ekf = recover = use_plus = true;
        else if (arg == "--ekf") ekf = true;
        else if (arg == "--recover") recover = true;
        else if (arg == "--pose-filter") filter_output = true;
        else if (arg == "--no-translation") use_trans = false;
        else if (arg == "--roi" && i + 1 < argc) roi_path = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--ep" && i + 1 < argc) ep = argv[++i];
        else throw std::runtime_error("Unknown option: " + arg);
    }

    cv::setNumThreads(1);
    if (filter_output && !use_plus) throw std::runtime_error("--pose-filter requires --plus");
    if (filter_output) use_stab = false;
    if (ekf && (!use_plus || filter_output))
        throw std::runtime_error("EKF needs --plus and excludes --pose-filter");
    if (m5 && roi_path.empty()) throw std::runtime_error("--m5/--m6 requires --roi");
    PoseEKF adaptive;
    PoseFilter filter;
    Station station(argv[1]);
    Detector net(argv[2], threads, ep);
    std::unique_ptr<ROIRefiner> roi_net;
    if (!roi_path.empty()) {
        roi_net = std::make_unique<ROIRefiner>(roi_path, threads, ep);
    }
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

    Window win(station, c, m6 && approx);
    if (ekf && !approx) use_stab = false;
    EvidenceGate gate;
    Stabilizer stabilizer(station, c);
    TranslationFit tfit(station, c);
    cv::Mat hud_full = cv::Mat::zeros(h, w, CV_8UC1);
    cv::Rect last_hud_rect;

    std::optional<Pose> prev;
    std::optional<Pose> continuity_pose;
    Pixels prior;
    int frame = 0, miss = 0, search = 0;
    int scan = 0;
    double factor = 1;
    SearchBudget search_budget;
    const int hud_len = std::max(25, int(std::min(w, h) * 0.08) | 1);
    std::cout << std::setprecision(12);
    do {
        const auto start = std::chrono::steady_clock::now();
        const bool local = !prior.empty();
        const bool restart = m5 && search_budget.restart(image,local,miss);
        if (restart) scan = search = 0;
        const double span = local ? cv::norm(prior[3] - prior[0]) : 0;
        cv::Rect roi;
        if (local) {
            roi = crop(image.size(), prior[6], span * (miss == 0 ? 2.9 : miss % 2 ? 2.1 : 3.6));
        } else {
            // Check full-frame first (now exact thanks to fixed non-square letterbox decode).
            constexpr double tiles[][3] = {
                {.5, .5, 0.}, {.5, .5, .46}, {.26, .48, .46}, {.74, .48, .46},
                {.5, .25, .46}, {.5, .75, .46}, {.5, .5, 1.}, {.30, .5, 1.},
                {.70, .5, 1.}, {.5, .5, .32}, {.5, .5, .68}};
            const auto& t = tiles[search++ % 11];
            roi = t[2] ? crop(image.size(), {w * t[0], h * t[1]}, h * t[2]) : cv::Rect(0, 0, w, h);
        }
        // The prior only locates the crop. A direct observation still requires
        // seven current-frame network points, inlays, and downstream checks.
        const bool can_track = m6 && local && approx && !miss;
        const bool direct = can_track && frame%12!=0 && span*factor < .33*h;
        int calls = direct ? 0 : 1;
        std::vector<Detection> hits;
        if (direct) {
            Pixels proposal=prior;
            for (int j=0;j<6;++j) proposal[j]=prior[6]+(prior[j]-prior[6])*factor;
            hits.push_back({std::move(proposal),0.});
        } else {
            hits=net.run(image,roi,local ? .28f : .45f);
        }
        // Extra views only on detector misses. Never relax the downstream evidence gate.
        // Keep cold-start coverage. Once lost, continue the primary rotating
        // tile search without repeated bursts of three extra network calls.
        const bool budget = m5 ? (local || miss < 3 || restart) : (local || miss < 3 || miss % 4 == 0);
        if (recover && hits.empty() && budget) {
            if (local) {
                ++calls;
                hits = net.run(image, crop(image.size(), prior[6], 2.35 * span), .22f);
            } else {
                // Interleave wide views and a 3x2 scan for distant panels.
                constexpr double views[][3] = {
                    {.5,.5,1}, {.75,.5,1}, {.25,.5,1},
                    {.5,.3,.60}, {.8,.3,.60}, {.2,.3,.60},
                    {.5,.7,.60}, {.8,.7,.60}, {.2,.7,.60}};
                const int attempts = m5 && miss && !restart ? 1 : 3;
                for (int i = 0; i < attempts && hits.empty(); ++i) {
                    const auto& v = views[scan];
                    scan = (scan + 1) % 9;
                    auto tile = crop(image.size(), {w*v[0], h*v[1]}, h*v[2]);
                    ++calls;
                    hits = net.run(image, tile, .32f);
                }
            }
        }
        auto detected = std::chrono::steady_clock::now();

        std::optional<Result> result;
        Pixels coarse, corners;
        std::map<int,InlayCenter> inlays;
        std::optional<Pose> final_pose;
        std::optional<cv::Point2d> flow;
        double score = 0.0;
        bool had_gray = false;
        std::string track_state = "LOST";

        bool from_roi=false;
        const bool retry = can_track && calls<=1;
        for (int pass=0; pass<=(retry ? 1 : 0) && !result; ++pass) {
          const bool tracked=direct && pass==0;
          if (pass) {
              ++calls;
              hits=net.run(image,direct ? roi : crop(image.size(),prior[6],span*2.35),.22f);
              detected=std::chrono::steady_clock::now();
          }
          for (auto& hit : hits) {
            const auto& raw_p = hit.points;
            double size = cv::norm(raw_p[3] - raw_p[0]);
            if (size < 20 || size > 1.5 * h || !raw_p[6].inside(cv::Rect2d(0, 0, w, h))) continue;
            if (local && (cv::norm(raw_p[6] - prior[6]) > .65 * span || size < .58 * span || size > 1.65 * span)) continue;
            if (!verify_station_contrast(image, raw_p[6], size)) continue;

            // Optional ROI-scoped HUD cyan stroke mask (avoids scanning full 1280x592 image).
            cv::Mat hud_arg;
            if (mask_hud) {
                if (last_hud_rect.area() > 0) hud_full(last_hud_rect).setTo(0);
                cv::Rect hbox = roi_bbox(image.size(), raw_p, direct ? 1.3 : 1.75);
                if (hbox.area() > 0) {
                    hud_cyan_mask(image(hbox), hud_len).copyTo(hud_full(hbox));
                    last_hud_rect = hbox;
                    hud_arg = hud_full;
                } else {
                    last_hud_rect = {};
                }
            }

            // Stage-2 ROIRefinerNet (optional via --roi).
            Pixels seed_pts = raw_p;
            ROIPrediction roi_pred;
            bool has_roi = false;
            if (roi_net) {
                roi_pred = roi_net->predict(image, raw_p, station, mask_hud, 2.75, hud_arg);
                has_roi = true;
                if (roi_pred.kp_valid) {
                    const double scale_ratio = hex_span_x(roi_pred.validated_points) / std::max(20.0, hex_span_x(raw_p));
                    if (!approx || scale_ratio < 1.12) {
                        seed_pts = roi_pred.validated_points;
                    }
                }
            }

            if (tracked) {
                if (roi_pred.inlays.size()<4) continue;
                if (roi_pred.kp_valid) seed_pts=roi_pred.validated_points;
                else if (!fit_planar_hex7(roi_pred.keypoints_img,station.keys,seed_pts) ||
                         std::abs(hex_span_x(seed_pts)/size-1.)>.28) continue;
                double conf=0;
                for (const auto& [id,slot]:roi_pred.inlays) conf+=slot.conf;
                hit.score=conf/roi_pred.inlays.size();
                if (hit.score<.70 || cv::norm(seed_pts[6]-prior[6])>.25*span) continue;
            }
            // Initial 3D pose with non-coplanar 3D inlay IPPE disambiguation when available.
            const std::optional<Pose> solve_hint = prev ? prev : continuity_pose;
            std::optional<Pose> pose = has_roi
                ? solve_with_inlays(station, c, seed_pts, roi_pred.inlays, solve_hint)
                : station.solve(c, seed_pts, solve_hint);
            if (!pose) continue;

            // Extract visible inlay contours (Guided) and optionally refine 6-DoF silhouette pose.
            std::map<int, Pixels> contours;
            if (has_roi || use_plus) {
                contours = extract_inlay_contours(
                    image, station, c, *pose, hud_arg, has_roi ? &roi_pred.inlays : nullptr);
                if (contours.size() >= 4) {
                    auto cfit = fit_contour_pose(station, c, contours, *pose, hex_span_x(seed_pts));
                    if (cfit.has_value()) pose = cfit;
                }
            }

            // Optional V5 Plus EvidenceGate with dynamic window cap (1/3/5).
            int max_win = 5;
            if (use_plus) {
                std::set<int> hits_set = supported_slots(seed_pts, contours);
                if (has_roi && hits_set.size() < 2) {
                    auto net_hits = supported_slots_from_centers(seed_pts, roi_pred.inlays, 0.38);
                    hits_set.insert(net_hits.begin(), net_hits.end());
                }
                if (hits_set.size() < 2) {
                    if (!had_gray) {
                        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
                        had_gray = true;
                    }
                    auto edge_hits = win.measure_slots(gray, *pose, hud_arg);
                    hits_set.insert(edge_hits.begin(), edge_hits.end());
                }
                auto dec = gate.check(true, true, seed_pts, hits_set);
                if (!dec.confirmed) continue;
                max_win = std::max(1, dec.window_limit);
            }

            if (!had_gray) {
                cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
                had_gray = true;
            }
            const int min_slots = prev ? 2 : 3;
            const int min_samples = prev ? 14 : (has_roi ? 20 : 26);
            auto r = win.step(gray, *pose, 0, hud_arg, max_win, min_slots, min_samples);
            if ((r.slots < 2 || r.samples < 14) && prev) {
                win.reset();
                auto alternative = *pose;
                alternative.r = prev->r;
                if (cv::norm(station.project(c, alternative), seed_pts) / std::sqrt(7.) < .07 * size)
                    r = win.step(gray, alternative, 0, hud_arg, max_win, 2, 14);
            }
            // In --roi mode with strong 3D inlay/contour support, accept pose even if edge window fell back.
            const bool strong_roi_support = has_roi && (roi_pred.inlays.size() >= 4 || contours.size() >= 4);
            if (!strong_roi_support && (r.slots < min_slots || r.samples < min_samples)) {
                win.reset();
                continue;
            }

            final_pose = r.refined ? r.pose : *pose;
            track_state = prev ? "TRACK" : "INIT";
            if (use_plus) {
                if (use_stab) {
                    flow = stabilizer.update(gray, true, track_state, final_pose).displacement;
                }
                if (use_trans) {
                    tfit.update(gray, true, final_pose, hud_arg);
                }
            }

            if (m5) {
                coarse = raw_p;
                corners = std::move(roi_pred.keypoints_img);
                inlays = std::move(roi_pred.inlays);
            }
            from_roi=tracked;
            score = hit.score;
            result = r;
            prev = final_pose;
            continuity_pose = final_pose;
            prior = station.project(c, *final_pose);
            miss = 0;
            break;
          }
        }
        if (!result) {
            win.reset();
            if (use_plus) {
                gate.reset();
                if (!had_gray) cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
                std::optional<Pose> none;
                if (use_stab && !prior.empty() && miss < 3) {
                    stabilizer.update(gray, false, "COAST", none);
                } else {
                    stabilizer.reset();
                }
                tfit.reset();
            }
            prev.reset();
            if (++miss >= 4) continuity_pose.reset();
            if (miss >= 6) prior.clear();
        }

        if (ekf) {
            if (final_pose && result)
                final_pose = adaptive.step(*final_pose, c, approx, result->slots, score, flow);
            else adaptive.reset();
        }
        if (m5) {
            if (final_pose) {
                const Pose base=*final_pose;
                final_pose=geometry.step(station,c,base,approx,coarse,corners,inlays);
                if (m6) final_pose=contour_output.step(station,c,base,*final_pose,approx,gray,
                                                       mask_hud ? hud_full : cv::Mat{});
                // When normal support is weak, a pair of consistent, independently
                // detected centers may nudge the output. Never use the crop prior.
                if (m6 && approx && !from_roi && result && result->slots<3 &&
                    corners.size()==7 && cv::norm(coarse[6]-corners[6])<.05*span) {
                    auto center=station.project(c,*final_pose)[6];
                    auto delta=(coarse[6]+corners[6])*.5-center;
                    double gain=std::min(.35,1.5/std::max(.01,cv::norm(delta)));
                    final_pose->t[0]+=gain*delta.x*final_pose->t[2]/c.K(0,0);
                    final_pose->t[1]+=gain*delta.y*final_pose->t[2]/c.K(1,1);
                }
            } else {
                geometry.reset();
                contour_output.reset();
            }
        }
        if (m6 && approx) factor = final_pose && prev ? std::clamp(prev->t[2]/final_pose->t[2],1.,1.25) : 1.;
        if (m6 && approx && result && final_pose)
            final_pose=contour_output.stabilize(c,*final_pose,flow,result->slots);
        if (filter_output) {
            if (final_pose) final_pose = filter.step(*final_pose, station, c);
            else filter.reset();
        }
        const auto end = std::chrono::steady_clock::now();
        if (count_search) std::cerr << "search " << frame << ' ' << calls << '\n';
        std::cout << frame++ << ' ' << std::chrono::duration<double, std::milli>(end - start).count()
                  << ' ' << std::chrono::duration<double, std::milli>(detected - start).count()
                  << ' ' << approx << ' ' << local << ' ' << hits.size() << ' ' << score;
        if (result && final_pose.has_value()) {
            std::cout << ' ' << result->slots << ' ' << result->frames;
            for (double v : final_pose->t.val) std::cout << ' ' << v;
            for (double v : final_pose->r.val) std::cout << ' ' << v;
        }
        std::cout << '\n';
    } while (cap.read(image));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
