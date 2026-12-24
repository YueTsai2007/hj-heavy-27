#include "contour_pose.hpp"
#include "roi_refiner.hpp"
#include "station.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace v5;

static void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

static double rot_err_deg(const cv::Vec3d& r1, const cv::Vec3d& r2) {
    cv::Matx33d R1, R2;
    cv::Rodrigues(r1, R1);
    cv::Rodrigues(r2, R2);
    cv::Vec3d dr;
    cv::Rodrigues(R1 * R2.t(), dr);
    return cv::norm(dr) * 180.0 / CV_PI;
}

static void test_contour_pose(const Station& st) {
    Camera cam{{900, 0, 320, 0, 900, 240, 0, 0, 1}, {}};
    Pose true_pose{{18.0, -12.0, 720.0}, {3.04, 0.14, -0.09}, 0.0};
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(18, 20, 22));
    auto polys = st.contours(cam, true_pose);
    for (const auto& poly : polys) {
        std::vector<cv::Point> pts;
        for (const auto& p : poly) pts.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::fillConvexPoly(img, pts, cv::Scalar(225, 228, 232), cv::LINE_AA);
    }

    // Perturb initial pose slightly (~8 mm, ~1.5 deg) and recover from traced contours.
    Pose perturbed{{true_pose.t[0] + 6.0, true_pose.t[1] - 5.0, true_pose.t[2] + 8.0},
                   {true_pose.r[0] + 0.02, true_pose.r[1] - 0.02, true_pose.r[2] + 0.01}, 0.5};
    auto contours = extract_inlay_contours(img, st, cam, perturbed);
    std::cout << "traced contours: " << contours.size() << "/6\n";
    check(contours.size() >= 5, "Expected >=5 traced contours on synthetic image");

    double span = cv::norm(st.project(cam, true_pose)[3] - st.project(cam, true_pose)[0]);
    auto fit = fit_contour_pose(st, cam, contours, perturbed, span);
    check(fit.has_value(), "fit_contour_pose failed to converge");
    double t_err = cv::norm(fit->t - true_pose.t);
    double r_err = rot_err_deg(fit->r, true_pose.r);
    double t_init = cv::norm(perturbed.t - true_pose.t);
    double r_init = rot_err_deg(perturbed.r, true_pose.r);
    std::cout << "contour recovery: t " << t_init << " -> " << t_err << " mm | r "
              << r_init << " -> " << r_err << " deg\n";
    check(t_err < t_init * 0.6 && t_err < 5.0, "Translation error did not shrink cleanly");
    check(r_err < r_init && r_err < 1.5, "Rotation error did not shrink cleanly");
}

static void test_ippe_disambiguation(const Station& st) {
    Camera cam{{900, 0, 640, 0, 900, 320, 0, 0, 1}, {}};
    std::mt19937 rng(77);
    std::normal_distribution<double> noise(0.0, 0.45);
    int ok_count = 0, total = 0;
    for (double yaw_d : {-10.0, -6.0, -3.5, 3.5, 6.0, 10.0}) {
        for (double pitch_d : {-5.0, 0.0, 5.0}) {
            cv::Matx33d R_tilt, F(1, 0, 0, 0, -1, 0, 0, 0, -1);
            cv::Rodrigues(cv::Vec3d(pitch_d * CV_PI / 180.0, yaw_d * CV_PI / 180.0, 0.0), R_tilt);
            cv::Matx33d R_true = R_tilt * F;
            cv::Vec3d rv_true;
            cv::Rodrigues(R_true, rv_true);
            Pose true_pose{{15.0, -10.0, 820.0}, rv_true, 0.0};

            auto kp7 = st.project(cam, true_pose);
            for (auto& p : kp7) { p.x += noise(rng); p.y += noise(rng); }

            std::vector<cv::Point3d> inl3(st.centers.begin(), st.centers.end());
            std::vector<cv::Point2d> inl2;
            cv::projectPoints(inl3, true_pose.r, true_pose.t, cam.K, cam.distortion, inl2);
            std::map<int, InlayCenter> obs;
            for (int i = 0; i < 6; ++i) {
                obs[i + 1] = InlayCenter{i + 1, {inl2[i].x + noise(rng), inl2[i].y + noise(rng)}, 0.9, 12.0};
            }
            auto sol = solve_with_inlays(st, cam, kp7, obs);
            if (sol && rot_err_deg(sol->r, true_pose.r) < 10.0) ++ok_count;
            ++total;
        }
    }
    std::cout << "3D inlay IPPE disambiguation: " << ok_count << "/" << total << "\n";
    check(ok_count == total, "IPPE disambiguation missed a near-frontal case");
}

static void test_roi_parity(const std::string& onnx_path, const std::string& roi_png, const std::string& ref_txt) {
    ROIRefiner refiner(onnx_path, 1, "cpu");
    cv::Mat roi = cv::imread(roi_png, cv::IMREAD_COLOR);
    check(!roi.empty() && roi.rows == 192 && roi.cols == 192, "Invalid parity ROI image");
    Pixels kp_roi;
    auto logits = refiner.run_raw(roi, kp_roi);
    check(logits.size() == 14 * 48 * 48 && kp_roi.size() == 7, "Bad ROIRefiner output size");

    std::ifstream ifs(ref_txt);
    check(ifs.is_open(), "Cannot open parity reference txt");
    double max_kp_diff = 0.0;
    for (int k = 0; k < 7; ++k) {
        double rx, ry;
        check(bool(ifs >> rx >> ry), "Short parity kp file");
        max_kp_diff = std::max(max_kp_diff, std::hypot(kp_roi[k].x - rx, kp_roi[k].y - ry));
    }
    double max_prob_diff = 0.0;
    for (int i = 0; i < 7 * 48 * 48; ++i) {
        double rp;
        check(bool(ifs >> rp), "Short parity prob file");
        double p = 1.0 / (1.0 + std::exp(-double(logits[i])));
        max_prob_diff = std::max(max_prob_diff, std::abs(p - rp));
    }
    std::cout << "ROIRefiner parity: max_kp_diff=" << max_kp_diff << " px, max_prob_diff=" << max_prob_diff << "\n";
    check(max_kp_diff < 0.05, "ROIRefiner keypoint parity exceeded 0.05 px");
    check(max_prob_diff < 1e-4, "ROIRefiner prob parity exceeded 1e-4");
}

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("test_roi_contour geometry.json [roi.onnx parity.png parity.txt]");
    Station st(argv[1]);
    test_contour_pose(st);
    test_ippe_disambiguation(st);
    if (argc == 5) {
        test_roi_parity(argv[2], argv[3], argv[4]);
    }
    std::cout << "test_roi_contour OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
