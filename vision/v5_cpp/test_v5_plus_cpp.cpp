#include "contour_output.hpp"
#include "search_budget.hpp"
#include "geometry_refiner.hpp"
#include "pose_ekf.hpp"
#include "pose_filter.hpp"
#include "guard.hpp"
#include "stabilizer.hpp"
#include "station.hpp"
#include "translation.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace v5;

static void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

static void draw_station(cv::Mat& img, const Station& st, const Camera& cam, const Pose& pose) {
    img.setTo(cv::Scalar(18));
    auto keys = st.project(cam, pose);
    std::vector<cv::Point> hex;
    for (int i = 0; i < 6; ++i) hex.emplace_back(cvRound(keys[i].x), cvRound(keys[i].y));
    cv::fillConvexPoly(img, hex, cv::Scalar(10));
    // Outer textured bevel markers so ring-LK has rich features.
    for (int k = 0; k < 12; ++k) {
        double a = k * CV_PI / 6.0;
        cv::Point2d q = keys[6] + cv::Point2d(std::cos(a), std::sin(a)) * (0.72 * cv::norm(keys[3] - keys[0]));
        cv::circle(img, {cvRound(q.x), cvRound(q.y)}, 4, cv::Scalar(140), -1);
    }
    auto polys = st.contours(cam, pose);
    for (const auto& poly : polys) {
        std::vector<cv::Point> pts;
        for (const auto& p : poly) pts.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::fillConvexPoly(img, pts, cv::Scalar(225));
    }
}

static void test_guard(const Station& st) {
    Camera cam{{900, 0, 320, 0, 900, 240, 0, 0, 1}, {}};
    Pose pose{{0, 0, 800}, {3.1415926535, 0, 0}, 0};
    auto keys = st.project(cam, pose);
    auto polys = st.contours(cam, pose);

    std::map<int, Pixels> all_c, one_c, bad_c;
    for (int i = 0; i < 6; ++i) all_c[i + 1] = polys[i];
    one_c[1] = polys[0];
    // Shifted far away outside slot 1 sector.
    Pixels far = polys[0];
    for (auto& p : far) p += cv::Point2d(180, 180);
    bad_c[1] = far;

    EvidenceGate gate;
    auto d0 = gate.check(true, true, keys, all_c);
    check(d0.confirmed && d0.slots == 6 && d0.window_limit == 5, "Expected 6 slots & window 5");
    auto d_bad = gate.check(true, true, keys, bad_c);
    check(!d_bad.confirmed && d_bad.reason == "no_support", "Expected rejection of out-of-sector contour");
    // Single slot without prior must be rejected.
    auto d_weak0 = gate.check(true, true, keys, one_c);
    check(!d_weak0.confirmed && d_weak0.reason == "weak", "Single slot without history must fail");
    // Single slot hold up to 3 frames after solid support.
    check(gate.check(true, true, keys, all_c).confirmed, "Re-lock with 6 slots");
    for (int h = 0; h < 3; ++h) {
        auto dh = gate.check(true, true, keys, one_c);
        check(dh.confirmed && dh.reason == "hold" && dh.window_limit == 3, "Expected single-slot hold");
    }
    auto d_exp = gate.check(true, true, keys, one_c);
    check(!d_exp.confirmed && d_exp.reason == "weak", "Hold must expire after 3 frames");
    std::cout << "EvidenceGate OK\n";
}

static void test_stabilizer(const Station& st) {
    Camera cam{{900, 0, 320, 0, 900, 240, 0, 0, 1}, {}};
    Stabilizer stab(st, cam);
    std::mt19937 rng(42);
    std::normal_distribution<double> jit(0.0, 4.0);
    cv::Mat frame(480, 640, CV_8UC1);
    std::vector<double> raw_x, stab_x;

    for (int i = 0; i < 12; ++i) {
        Pose truth{{10.0 + 1.5 * i, -5.0, 750.0}, {3.10, 0.05, -0.04}, 0.0};
        draw_station(frame, st, cam, truth);
        Pose noisy{{truth.t[0] + jit(rng), truth.t[1] + jit(rng), truth.t[2]}, truth.r, 0.5};
        std::optional<Pose> p = noisy;
        auto s = stab.update(frame, true, "TRACK", p);
        raw_x.push_back(noisy.t[0] - truth.t[0]);
        stab_x.push_back(p->t[0] - truth.t[0]);
        if (i >= 2) check(s.stabilized, "Expected stabilizer active on tracked textured station");
    }
    auto rms = [](const std::vector<double>& v) {
        double s = 0;
        for (size_t i = 2; i < v.size(); ++i) s += v[i] * v[i];
        return std::sqrt(s / double(v.size() - 2));
    };
    double r_raw = rms(raw_x), r_stab = rms(stab_x);
    std::cout << "Stabilizer RMS tx err: raw=" << r_raw << " mm -> stab=" << r_stab << " mm\n";
    check(r_stab < r_raw, "Stabilizer should reduce lateral jitter RMS");

    // Coast prediction for 2 frames while LOST/COAST.
    std::optional<Pose> empty_pose;
    auto pred1 = stab.update(frame, false, "COAST", empty_pose);
    check(pred1.prediction.has_value(), "Expected coast prediction frame 1");
    std::cout << "Stabilizer OK\n";
}

static void test_translation_fit(const Station& st) {
    Camera cam{{900, 0, 320, 0, 900, 240, 0, 0, 1}, {}};
    TranslationFit tfit(st, cam);
    Pose truth{{5.0, -8.0, 680.0}, {3.08, 0.10, -0.08}, 0.0};
    cv::Mat frame(480, 640, CV_8UC1);
    draw_station(frame, st, cam, truth);

    // Offset initial translation by ~2 mm laterally (within 3 px gate).
    Pose shifted{{truth.t[0] + 1.8, truth.t[1] - 1.5, truth.t[2]}, truth.r, 0.5};
    double err_before = cv::norm(cv::Point2d(shifted.t[0] - truth.t[0], shifted.t[1] - truth.t[1]));
    std::optional<Pose> p = shifted;
    bool used = tfit.update(frame, true, p);
    double err_after = cv::norm(cv::Point2d(p->t[0] - truth.t[0], p->t[1] - truth.t[1]));
    std::cout << "TranslationFit: used=" << used << " xy_err " << err_before << " -> " << err_after << " mm\n";
    check(used && err_after < err_before, "TranslationFit should reduce lateral offset");
    std::cout << "TranslationFit OK\n";
}

static void test_pose_filter(const Station& st) {
    Camera cam{{930,0,639.5,0,930,295.5,0,0,1}, {}};
    PoseFilter filter;
    Pose m{{0,0,1000}, {CV_PI-0.015,0,0}, 0};
    for (int i=0; i<6; ++i) {
        m.t[0] = 3*i;
        m.r[0] = CV_PI-0.015+0.01*i;
        if (m.r[0] > CV_PI) m.r[0] -= 2*CV_PI;
        auto out = filter.step(m, st, cam);
        check(cv::norm(st.project(cam, out), st.project(cam, m)) < 1e-5,
              "constant velocity across Rodrigues branch cut");
    }
    m.t[0] += 3.4;
    m.r[0] += 0.01;
    auto out = filter.step(m, st, cam);
    check(out.t[0] < m.t[0] && out.t[0] > m.t[0]-0.4, "damp small jitter");
    m.t[0] += 6;
    m.r[0] += 0.01;
    check(cv::norm(filter.step(m, st, cam).t-m.t) == 0, "pixel bound");
    filter.reset();
    check(cv::norm(filter.step(m, st, cam).t-m.t) == 0, "reacquire");
    filter.step(m, st, cam);
    m.t[2] += 100;
    check(cv::norm(filter.step(m, st, cam).t-m.t) == 0, "depth jump");
}

static void test_ekf() {
    Camera c{{1000,0,640,0,1000,296,0,0,1}, {}};
    PoseEKF ekf;
    Pose m{{0,0,1000}, {CV_PI-.03,0,0}, 0};
    for (int i=0;i<120;++i) {
        m.t[0]=5*i;
        m.r[0]=CV_PI-.03+.01*i;
        if (m.r[0]>CV_PI) m.r[0]-=2*CV_PI;
        auto out=ekf.step(m,c,false,5,.98);
        cv::Matx33d a,b;
        cv::Rodrigues(out.r,a);
        cv::Rodrigues(m.r,b);
        check(cv::norm(out.t-m.t)<.1 && cv::norm(a-b)<.002,"EKF constant twist");
    }
    ekf.reset();
    m.t={0,0,1000};
    PoseEKF weak;
    for (int i=0;i<30;++i) {
        ekf.step(m,c,false,6,1);
        weak.step(m,c,false,6,1);
    }
    m.t[0]=2;
    auto good=ekf.step(m,c,false,6,1);
    auto poor=weak.step(m,c,false,1,.4);
    check(good.t[0]>poor.t[0] && poor.t[0]>0,"EKF evidence weighting");
    m.t[0]=150;
    check(cv::norm(ekf.step(m,c,false,5,1).t-m.t)==0,"EKF discontinuity reset");
    ekf.reset();
    check(cv::norm(ekf.step(m,c,true,5,1).t-m.t)==0,"EKF reacquisition");
    for (int i=0;i<30;++i) {
        m.t[0]+=i%2 ? -12 : 12;
        auto out=ekf.step(m,c,true,3,.9,cv::Point2d(i%2 ? -12 : 12,0));
        check(cv::norm(out.t-m.t)<.01,"EKF flow control");
    }
    m.t[0]+=18;
    check(cv::norm(ekf.step(m,c,true,2,.7).t-m.t)<=2.501,"EKF output bound");
    m.t[2]=0;
    try {
        ekf.step(m,c,true,1,1);
        check(false,"EKF invalid depth");
    } catch (const std::invalid_argument&) {}
}

static void test_geometry_refiner(const Station& st) {
    Camera cam{{950,0,640,0,950,296,0,0,1}, {}};
    GeometryRefiner scale,approach,lateral;
    for (int i=0;i<8;++i) {
        Pose truth{{20,5,1000.-20*i},{CV_PI,0,0},0};
        auto points=st.project(cam,truth);
        std::vector<cv::Point3d> model;
        for (auto v:st.centers) model.emplace_back(v);
        Pixels projected;
        cv::projectPoints(model,truth.r,truth.t,cam.K,cam.distortion,projected);
        std::map<int,InlayCenter> slots;
        for (int j=0;j<6;++j) slots[j+1]={j+1,projected[j],1,1};
        Pose far=truth;
        far.t*=1.2;
        auto corrected=scale.step(st,cam,far,true,points,points,slots);
        check(cv::norm(corrected.t-truth.t)<.1,"scale from two planes");
        check(cv::norm(st.project(cam,corrected)[6]-points[6])<1e-8,"scale preserves ray");
        Pose tilted=truth;
        tilted.r[0]-=.14;
        tilted.t[2]+=2;
        auto aligned=approach.step(st,cam,tilted,false,points,points,slots);
        if (i>=2) {
            check(std::abs(aligned.t[2]-tilted.t[2])<1e-6,"retain filtered depth");
            check(cv::norm(st.project(cam,aligned),points)<1.,"joint bearing and rotation");
        }
        tilted.t[0]+=30*i;
        auto unchanged=lateral.step(st,cam,tilted,false,points,points,slots);
        check(cv::norm(unchanged.r-tilted.r)==0 && cv::norm(unchanged.t-tilted.t)==0,
              "lateral bypass");
        check(cv::norm(scale.step(st,cam,far,true,points,points,{}).t-far.t)==0,
              "missing evidence");
    }
}

static void test_contour_output(const Station& st) {
    Camera c{{930,0,320,0,930,240,0,0,1}, {}};
    Pose m{{0,0,900},{CV_PI,0,0},0};
    Pixels q=st.project(c,m);
    cv::Mat gray(480,640,CV_8U,cv::Scalar(210));
    check(!ContourOutput::contour(gray,q),"flat region cannot refine scale");
    std::vector<cv::Point> expanded;
    for (size_t i=0;i<6;++i) expanded.emplace_back(q[6]+1.05*(q[i]-q[6]));
    cv::fillConvexPoly(gray,expanded,cv::Scalar(12),cv::LINE_AA);
    cv::GaussianBlur(gray,gray,{7,7},1.);
    auto s=ContourOutput::contour(gray,q);
    check(s && std::abs(*s-.05)<.025,"outward edge fit");
    check(!ContourOutput::contour(gray,q,cv::Mat(gray.size(),CV_8U,cv::Scalar(255))),
          "mask rejects edges");
    ContourOutput tracker;
    Pose updated=tracker.step(st,c,m,m,true,gray);
    check(updated.t[2]<m.t[2] && cv::norm(st.project(c,updated)[6]-q[6])<1e-8,
          "contour leaves center unchanged");
    tracker.reset();
    tracker.stabilize(c,m,{},4);
    Pose noisy=m;
    noisy.t[2]+=30;
    auto smooth=tracker.stabilize(c,noisy,cv::Point2d(1,0),4);
    check(smooth.t[2]<noisy.t[2] && smooth.t[2]>m.t[2],"range smoothing");
    tracker.reset();
    check(cv::norm(tracker.stabilize(c,noisy,{},4).t-noisy.t)<1e-6,"range reacquisition");
    Pose fit=m;
    fit.t[0]+=4;
    auto first=tracker.step(st,c,m,fit,false,gray);
    auto release=tracker.step(st,c,m,m,false,gray);
    check(first.t[0]>release.t[0] && release.t[0]>0 && first.t[0]<4,
          "continuous correction through release");
    tracker.reset();
    check(cv::norm(tracker.step(st,c,m,m,false,gray).t-m.t)==0,"reset on gap");
}

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("test_v5_plus_cpp geometry.json");
    Station st(argv[1]);
    SearchBudget budget;
    cv::Mat dark(80,160,CV_8UC3,cv::Scalar::all(10));
    cv::Mat bright(80,160,CV_8UC3,cv::Scalar::all(110));
    check(!budget.restart(dark,false,3),"initialize search budget");
    check(!budget.restart(dark,false,4),"no repeat on stationary background");
    check(budget.restart(bright,false,5),"cut restarts search");
    check(!budget.restart(dark,false,6),"respect cooldown");
    check(!budget.restart(bright,true,0),"ignore cuts during tracking");
    test_contour_output(st);
    test_geometry_refiner(st);
    test_ekf();
    test_pose_filter(st);
    test_guard(st);
    test_stabilizer(st);
    test_translation_fit(st);
    std::cout << "test_v5_plus_cpp OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
