#include "contour_pose.hpp"
#include "utils.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace v5 {

namespace {

double percentile_u8(const cv::Mat& mat, double fraction) {
    std::vector<uchar> vals;
    vals.reserve(size_t(mat.rows) * mat.cols);
    for (int y = 0; y < mat.rows; ++y) {
        const uchar* r = mat.ptr<uchar>(y);
        vals.insert(vals.end(), r, r + mat.cols);
    }
    if (vals.empty()) return 0.0;
    size_t idx = std::min(vals.size() - 1, size_t(fraction * vals.size()));
    auto mid = vals.begin() + std::ptrdiff_t(idx);
    std::nth_element(vals.begin(), mid, vals.end());
    return double(*mid);
}

bool silhouette_system(const std::vector<const std::vector<cv::Point3d>*>& polygons,
                       const std::vector<cv::Vec3d>& observed,
                       const cv::Vec3d& rv, const cv::Vec3d& tv,
                       const cv::Matx33d& K,
                       cv::Mat& residual_out, cv::Mat& jac_out) {
    const size_t n_poly = polygons.size();
    residual_out = cv::Mat::zeros(int(n_poly * 3), 1, CV_64F);
    jac_out = cv::Mat::zeros(int(n_poly * 3), 6, CV_64F);
    const cv::Vec<double, 5> zero_d(0, 0, 0, 0, 0);

    for (size_t pi = 0; pi < n_poly; ++pi) {
        const auto& poly = *polygons[pi];
        const size_t m = poly.size();
        if (m < 3) return false;
        std::vector<cv::Point2d> uv;
        cv::Mat J;
        cv::projectPoints(poly, rv, tv, K, zero_d, uv, J);
        // Center polygon at observed centroid for numerical stability.
        std::vector<cv::Point2d> loc(m);
        for (size_t i = 0; i < m; ++i) {
            loc[i] = {uv[i].x - observed[pi][0], uv[i].y - observed[pi][1]};
        }

        double twice_area = 0.0;
        cv::Point2d num(0.0, 0.0);
        double d_area[6]{};
        double d_num_x[6]{}, d_num_y[6]{};

        for (size_t i = 0; i < m; ++i) {
            const size_t j = (i + 1) % m;
            const double lx = loc[i].x, ly = loc[i].y;
            const double ox = loc[j].x, oy = loc[j].y;
            const double cross = lx * oy - ly * ox;
            twice_area += cross;
            num.x += (lx + ox) * cross;
            num.y += (ly + oy) * cross;

            const double* dx_i = J.ptr<double>(int(2 * i));
            const double* dy_i = J.ptr<double>(int(2 * i + 1));
            const double* dx_j = J.ptr<double>(int(2 * j));
            const double* dy_j = J.ptr<double>(int(2 * j + 1));
            for (int k = 0; k < 6; ++k) {
                const double dc = dx_i[k] * oy - dy_i[k] * ox + dy_j[k] * lx - dx_j[k] * ly;
                d_area[k] += dc;
                d_num_x[k] += (dx_i[k] + dx_j[k]) * cross + (lx + ox) * dc;
                d_num_y[k] += (dy_i[k] + dy_j[k]) * cross + (ly + oy) * dc;
            }
        }
        if (std::abs(twice_area) < 1.0) return false;

        const double off_x = num.x / (3.0 * twice_area);
        const double off_y = num.y / (3.0 * twice_area);
        const double side = std::sqrt(std::abs(twice_area) * 0.5);
        const double r_side = side - std::sqrt(observed[pi][2]);

        const int row0 = int(pi * 3);
        residual_out.at<double>(row0 + 0) = off_x;
        residual_out.at<double>(row0 + 1) = off_y;
        residual_out.at<double>(row0 + 2) = r_side;
        for (int k = 0; k < 6; ++k) {
            jac_out.at<double>(row0 + 0, k) = (d_num_x[k] / 3.0 - off_x * d_area[k]) / twice_area;
            jac_out.at<double>(row0 + 1, k) = (d_num_y[k] / 3.0 - off_y * d_area[k]) / twice_area;
            jac_out.at<double>(row0 + 2, k) = 0.5 * side * d_area[k] / twice_area;
        }
    }
    return true;
}

bool has_nonzero_dist(const cv::Vec<double, 5>& d) {
    for (int i = 0; i < 5; ++i)
        if (std::abs(d[i]) > 1e-12) return true;
    return false;
}

}  // namespace

Pixels trace_inlay(const cv::Mat& bgr, cv::Point2d seed, cv::Point2d tangent, double span,
                   const cv::Mat& hud_mask) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || !(span > 8.0) ||
        !std::isfinite(seed.x) || !std::isfinite(seed.y))
        return {};
    const int radius = int(std::ceil(0.31 * span));
    const int cx = int(std::lround(seed.x)), cy = int(std::lround(seed.y));
    const int x0 = std::max(0, cx - radius), y0 = std::max(0, cy - radius);
    const int x1 = std::min(bgr.cols, cx + radius + 1);
    const int y1 = std::min(bgr.rows, cy + radius + 1);
    if (x1 - x0 < 8 || y1 - y0 < 8) return {};
    cv::Mat tile = bgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));

    std::vector<cv::Mat> ch;
    cv::split(tile, ch);
    cv::Mat signal;
    cv::max(ch[0], ch[1], signal);
    cv::max(signal, ch[2], signal);

    const int u = cx - x0, v = cy - y0;
    if (u < 0 || u >= signal.cols || v < 0 || v >= signal.rows) return {};
    const int r = std::max(1, cvRound(0.038 * span));
    cv::Rect mid_box(std::max(0, u - r), std::max(0, v - r),
                     std::min(signal.cols, u + r + 1) - std::max(0, u - r),
                     std::min(signal.rows, v + r + 1) - std::max(0, v - r));
    const double bg = percentile_u8(signal, 0.25);
    const double peak = percentile_u8(signal(mid_box), 0.80);
    if (peak - bg < 20.0) return {};

    const bool use_hud = !hud_mask.empty() && hud_mask.size() == bgr.size();
    const double tan_norm = std::max(cv::norm(tangent), 1.0);
    Pixels best;
    double best_cost = 1e90;

    constexpr double alphas[] = {0.5, 0.67, 0.82, 0.91, 0.955};
    for (double alpha : alphas) {
        cv::Mat mask = signal > (bg + alpha * (peak - bg));
        if (use_hud) {
            mask.setTo(0, hud_mask(cv::Rect(x0, y0, mask.cols, mask.rows)) > 0);
        }
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours) {
            const double area = cv::contourArea(contour);
            if (!(area > 0.004 * span * span && area < 0.085 * span * span)) continue;
            const cv::Rect br = cv::boundingRect(contour);
            if (br.x == 0 || br.y == 0 || br.x + br.width >= mask.cols || br.y + br.height >= mask.rows)
                continue;
            cv::RotatedRect rr = cv::minAreaRect(contour);
            cv::Point2f box[4];
            rr.points(box);
            const cv::Point2d e0(box[1].x - box[0].x, box[1].y - box[0].y);
            const cv::Point2d e1(box[2].x - box[1].x, box[2].y - box[1].y);
            const double s0 = cv::norm(e0), s1 = cv::norm(e1);
            const double length = std::max(s0, s1);
            const double thin = std::min(s0, s1);
            if (!(length > 0.16 * span && length < 0.52 * span) ||
                thin < 2.0 || thin > 0.65 * length || area < 0.52 * thin * length)
                continue;
            const cv::Point2d long_axis = (s0 >= s1 ? e0 : e1) * (1.0 / std::max(length, 1e-6));
            const double alignment = std::abs(long_axis.dot(tangent)) / tan_norm;
            const cv::Point2d bcenter(rr.center.x, rr.center.y);
            const double offset = cv::norm(bcenter - cv::Point2d(u, v)) / span;
            if (alignment < 0.82 || offset > 0.11) continue;
            const double cost = offset + 0.25 * (1.0 - alignment) + 0.06 * (alpha - 0.5);
            if (cost < best_cost) {
                best_cost = cost;
                std::vector<cv::Point> approx;
                cv::approxPolyDP(contour, approx, std::max(0.65, 0.004 * span), true);
                best.clear();
                best.reserve(approx.size());
                for (const auto& pt : approx) best.emplace_back(double(pt.x + x0), double(pt.y + y0));
            }
        }
    }
    return best;
}

std::map<int, Pixels> extract_inlay_contours(const cv::Mat& bgr, const Station& station,
                                             const Camera& cam, const Pose& pose,
                                             const cv::Mat& hud_mask,
                                             const std::map<int, InlayCenter>* hints) {
    std::map<int, Pixels> out;
    Pixels keys_uv = station.project(cam, pose);
    const double span = hex_span_x(keys_uv);
    if (span < 28.0) return out;
    cv::Matx33d R;
    cv::Rodrigues(pose.r, R);
    const cv::Vec3d eye = -(R.t() * pose.t);

    std::vector<cv::Point3d> pts3;
    pts3.reserve(12);
    for (int i = 0; i < 6; ++i) {
        pts3.emplace_back(station.centers[i]);
        // Tangent direction along long edge approximated from polygon midpoint chord.
        const auto& poly = station.inlays[i];
        cv::Point3d d = poly[poly.size() / 2] - poly[0];
        cv::Point3d edge_tan = d - (d.dot(cv::Point3d(station.normals[i]))) * cv::Point3d(station.normals[i]);
        double dn = cv::norm(edge_tan);
        pts3.emplace_back(station.centers[i][0] + (dn > 1e-6 ? edge_tan.x / dn * 10.0 : 10.0),
                          station.centers[i][1] + (dn > 1e-6 ? edge_tan.y / dn * 10.0 : 0.0),
                          station.centers[i][2] + (dn > 1e-6 ? edge_tan.z / dn * 10.0 : 0.0));
    }
    Pixels proj;
    cv::projectPoints(pts3, pose.r, pose.t, cam.K, cam.distortion, proj);

    // Compute robust edge tangent directly from the corresponding front hex edge.
    static constexpr int slot_edge[6] = {1, 2, 3, 4, 5, 0};
    for (int s = 0; s < 6; ++s) {
        const cv::Vec3d view = eye - station.centers[s];
        if (view.dot(station.normals[s]) <= 0.08 * cv::norm(view)) continue;
        cv::Point2d seed = proj[2 * s];
        if (hints != nullptr) {
            auto it = hints->find(s + 1);
            if (it != hints->end() && it->second.conf >= 0.35 &&
                cv::norm(it->second.uv - seed) < 0.25 * span) {
                seed = it->second.uv;
            }
        }
        const int e = slot_edge[s];
        cv::Point2d tangent = keys_uv[(e + 1) % 6] - keys_uv[e];
        if (cv::norm(tangent) < 1.0) tangent = proj[2 * s + 1] - proj[2 * s];
        Pixels poly = trace_inlay(bgr, seed, tangent, span, hud_mask);
        if (poly.size() >= 3) out[s + 1] = std::move(poly);
    }
    return out;
}

std::optional<Pose> fit_contour_pose(const Station& station, const Camera& cam,
                                     const std::map<int, Pixels>& contours,
                                     const Pose& init, double span) {
    if (contours.size() < 4 || span < 60.0) return {};
    const bool dist = has_nonzero_dist(cam.distortion);
    const cv::Vec<double, 5> zero_d(0, 0, 0, 0, 0);

    std::vector<const std::vector<cv::Point3d>*> polygons;
    std::vector<cv::Vec3d> targets;
    for (const auto& [slot, verts] : contours) {
        if (slot < 1 || slot > 6 || verts.size() < 3) continue;
        std::vector<cv::Point2f> uv_f;
        uv_f.reserve(verts.size());
        for (const auto& p : verts) uv_f.emplace_back(float(p.x), float(p.y));
        if (dist) {
            std::vector<cv::Point2f> und;
            cv::undistortPoints(uv_f, und, cam.K, cam.distortion, cv::noArray(), cam.K);
            uv_f.swap(und);
        }
        cv::Moments m = cv::moments(uv_f);
        if (m.m00 < 45.0) continue;
        const cv::Point2d obs_c(m.m10 / m.m00, m.m01 / m.m00);
        const double obs_area = m.m00 + 0.5 * cv::arcLength(uv_f, true);

        const auto& poly3d = station.inlays[slot - 1];
        std::vector<cv::Point2d> proj_d;
        cv::projectPoints(poly3d, init.r, init.t, cam.K, zero_d, proj_d);
        std::vector<cv::Point2f> proj_f;
        proj_f.reserve(proj_d.size());
        cv::Point2d proj_mean(0.0, 0.0);
        for (const auto& p : proj_d) {
            proj_f.emplace_back(float(p.x), float(p.y));
            proj_mean += p;
        }
        const double expected = cv::contourArea(proj_f);
        proj_mean *= (1.0 / double(proj_f.size()));
        if (obs_area > 0.57 * expected && obs_area < 1.55 * expected &&
            cv::norm(proj_mean - obs_c) < 0.075 * span) {
            polygons.push_back(&poly3d);
            targets.emplace_back(obs_c.x, obs_c.y, obs_area);
        }
    }
    if (targets.size() < 4) return {};

    cv::Vec3d r = init.r, t = init.t;
    const double reg_diag[6] = {10.0, 10.0, 10.0, 0.03, 0.03, 0.015};
    for (int iter = 0; iter < 4; ++iter) {
        cv::Mat res, J;
        if (!silhouette_system(polygons, targets, r, t, cam.K, res, J)) return {};
        const int n_p = int(targets.size());
        cv::Mat H = cv::Mat::zeros(6, 6, CV_64F);
        cv::Mat rhs = cv::Mat::zeros(6, 1, CV_64F);
        for (int i = 0; i < n_p; ++i) {
            const int r0 = i * 3;
            const double rx = res.at<double>(r0), ry = res.at<double>(r0 + 1), rs = res.at<double>(r0 + 2);
            const double r_norm = std::sqrt(rx * rx + ry * ry + rs * rs);
            const double w_h = std::min(1.0, 2.0 / std::max(0.01, r_norm));
            const double w_row[3] = {w_h, w_h, w_h * 0.30};
            for (int row = 0; row < 3; ++row) {
                const double ww = w_row[row] * w_row[row];
                const double rv = res.at<double>(r0 + row);
                const double* jr = J.ptr<double>(r0 + row);
                for (int a = 0; a < 6; ++a) {
                    rhs.at<double>(a) -= ww * jr[a] * rv;
                    for (int b = 0; b < 6; ++b) H.at<double>(a, b) += ww * jr[a] * jr[b];
                }
            }
        }
        const double diff[6] = {init.r[0] - r[0], init.r[1] - r[1], init.r[2] - r[2],
                                init.t[0] - t[0], init.t[1] - t[1], init.t[2] - t[2]};
        for (int a = 0; a < 6; ++a) {
            const double rr = reg_diag[a] * reg_diag[a];
            H.at<double>(a, a) += rr;
            rhs.at<double>(a) += rr * diff[a];
        }
        cv::Mat dx;
        if (!cv::solve(H, rhs, dx, cv::DECOMP_CHOLESKY) || !cv::checkRange(dx)) return {};
        r += cv::Vec3d(dx.at<double>(0), dx.at<double>(1), dx.at<double>(2));
        t += cv::Vec3d(dx.at<double>(3), dx.at<double>(4), dx.at<double>(5));
        if (cv::norm(r - init.r) > 0.16 || cv::norm(t - init.t) > 0.06 * init.t[2] || t[2] <= 50.0)
            return {};
    }

    cv::Mat final_res, final_J;
    if (!silhouette_system(polygons, targets, r, t, cam.K, final_res, final_J)) return {};
    for (size_t i = 0; i < targets.size(); ++i) {
        const double cx = final_res.at<double>(int(i * 3));
        const double cy = final_res.at<double>(int(i * 3 + 1));
        if (std::hypot(cx, cy) > std::max(1.4, 0.012 * span)) return {};
    }
    return Pose{t, r, init.rms};
}

std::optional<Pose> solve_with_inlays(const Station& station, const Camera& cam,
                                      const Pixels& hex7,
                                      const std::map<int, InlayCenter>& inlays,
                                      std::optional<Pose> previous) {
    if (inlays.size() < 3) return station.solve(cam, hex7, previous);
    if (hex7.size() != 7 || !(cam.K(0, 0) > 0 && cam.K(1, 1) > 0)) return {};
    const double width = hex_span_x(hex7);
    if (width < 12.0) return {};
    for (int i = 0; i < 6; ++i) {
        auto side = hex7[(i + 1) % 6] - hex7[i];
        if (side.cross(hex7[6] - hex7[i]) <= 0 || side.cross(hex7[(i + 2) % 6] - hex7[i]) <= 0) return {};
    }

    std::vector<cv::Point3d> inl3;
    std::vector<cv::Point2d> inl2;
    std::vector<double> inl_w;
    for (const auto& [sid, ob] : inlays) {
        if (sid < 1 || sid > 6 || ob.conf < 0.25) continue;
        inl3.emplace_back(station.centers[sid - 1]);
        inl2.push_back(ob.uv);
        inl_w.push_back(ob.conf);
    }
    if (inl3.size() < 3) return station.solve(cam, hex7, previous);

    std::vector<cv::Mat> rs, ts;
    try {
        cv::solvePnPGeneric(station.keys, hex7, cam.K, cam.distortion, rs, ts, false, cv::SOLVEPNP_IPPE);
    } catch (const cv::Exception&) {
        return station.solve(cam, hex7, previous);
    }

    std::optional<Pose> best;
    double best_cost = 1e90;
    const double huber_d = std::max(2.5, 0.03 * width);

    for (size_t bi = 0; bi < rs.size(); ++bi) {
        if (!cv::checkRange(rs[bi]) || !cv::checkRange(ts[bi])) continue;
        cv::Mat r = rs[bi].clone(), t = ts[bi].clone();
        cv::solvePnPRefineLM(station.keys, hex7, cam.K, cam.distortion, r, t);
        Pose p{cv::Vec3d(t), cv::Vec3d(r), 0.0};
        cv::Matx33d R;
        cv::Rodrigues(p.r, R);
        if (p.t[2] <= 30.0 || (R * cv::Vec3d(0, 0, 1)).dot(p.t) >= 0.0) continue;
        bool visible = true;
        for (const auto& a : station.keys)
            if ((R * cv::Vec3d(a) + p.t)[2] <= 0.0) visible = false;
        if (!visible) continue;
        p.rms = cv::norm(station.project(cam, p), hex7) / std::sqrt(7.0);
        if (!std::isfinite(p.rms) || p.rms > std::max(2.5, 0.035 * width)) continue;

        // Evaluate non-coplanar 3D inlay Huber reprojection cost on this branch.
        Pixels proj_inl;
        cv::projectPoints(inl3, p.r, p.t, cam.K, cam.distortion, proj_inl);
        double cost = 0.0;
        for (size_t j = 0; j < inl3.size(); ++j) {
            double e = cv::norm(proj_inl[j] - inl2[j]);
            double rho = (e <= huber_d) ? (0.5 * e * e) : huber_d * (e - 0.5 * huber_d);
            cost += inl_w[j] * rho;
        }
        cost = cost / double(inl3.size()) + 0.6 * p.rms;
        if (previous) {
            cv::Matx33d last;
            cv::Rodrigues(previous->r, last);
            cv::Vec3d delta;
            cv::Rodrigues(R * last.t(), delta);
            cost += std::min(1.5, 1.2 * cv::norm(delta));
        }
        if (cost < best_cost) {
            best_cost = cost;
            best = p;
        }
    }
    return best;
}

}  // namespace v5
