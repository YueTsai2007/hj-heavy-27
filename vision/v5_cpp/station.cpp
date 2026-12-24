#include "station.hpp"
#include <cmath>
#include <stdexcept>

namespace v5 {
static cv::Point3d readPoint(cv::FileNode p) {
    if (!p.isSeq() || p.size()!=3) throw std::runtime_error("Invalid CAD point");
    cv::Point3d q(p[0].real(),p[1].real(),p[2].real());
    if (!std::isfinite(q.dot(q))) throw std::runtime_error("Nonfinite CAD point");
    return q;
}

Station::Station(const std::string& path) {
    cv::FileStorage fs(path,cv::FileStorage::READ);
    if (!fs.isOpened() || fs["unit"].string()!="mm") throw std::runtime_error("Expected CAD in mm");
    for (auto p:fs["front_hex_corners_mm"]) keys.push_back(readPoint(p));
    keys.push_back(readPoint(fs["rib_junction_mm"]));
    if (keys.size()!=7) throw std::runtime_error("Expected seven points");
    for (auto p:keys) if (std::abs(p.z)>1e-6) throw std::runtime_error("Expected planar keys");
    for (auto slot:fs["inlays"]) {
        auto& poly=inlays.at(int(slot["slot_id"])-1);
        if (!poly.empty()) throw std::runtime_error("Duplicate slot");
        const auto index=int(slot["slot_id"])-1;
        normals[index]=cv::Vec3d(readPoint(slot["normal"]));
        centers[index]=cv::Vec3d(readPoint(slot["center_mm"]));
        for (auto p:slot["polygon_mm"]) poly.push_back(readPoint(p));
    }
    for (auto& poly:inlays) if (poly.size()<3) throw std::runtime_error("Missing slot");
}

Pixels Station::project(const Camera& c,const Pose& p) const {
    Pixels out;
    cv::projectPoints(keys,p.r,p.t,c.K,c.distortion,out);
    return out;
}

std::array<Pixels,6> Station::contours(const Camera& c,const Pose& p) const {
    std::array<Pixels,6> out;
    for (size_t i=0;i<out.size();++i)
        cv::projectPoints(inlays[i],p.r,p.t,c.K,c.distortion,out[i]);
    return out;
}

std::optional<Pose> Station::solve(const Camera& c,const Pixels& uv,
                                   std::optional<Pose> previous) const {
    if (uv.size()!=7 || !(c.K(0,0)>0 && c.K(1,1)>0) ||
        !cv::checkRange(cv::Mat(c.K)) || !cv::checkRange(cv::Mat(c.distortion))) return {};
    for (auto p:uv) if (!std::isfinite(p.dot(p))) return {};
    const double width=cv::norm(uv[3]-uv[0]);
    if (width<12) return {};
    for (int i=0;i<6;++i) {
        auto side=uv[(i+1)%6]-uv[i];
        if (side.cross(uv[6]-uv[i])<=0 || side.cross(uv[(i+2)%6]-uv[i])<=0) return {};
    }
    std::vector<cv::Mat> rs,ts;
    std::optional<Pose> best;
    double score=1e90;
    try {
        cv::solvePnPGeneric(keys,uv,c.K,c.distortion,rs,ts,false,cv::SOLVEPNP_IPPE);
        for (size_t i=0;i<rs.size();++i) {
            if (!cv::checkRange(rs[i]) || !cv::checkRange(ts[i])) continue;
            cv::solvePnPRefineLM(keys,uv,c.K,c.distortion,rs[i],ts[i]);
            Pose p{cv::Vec3d(ts[i]),cv::Vec3d(rs[i]),0};
            cv::Matx33d R;
            cv::Rodrigues(p.r,R);
            if (p.t[2]<=0 || (R*cv::Vec3d(0,0,1)).dot(p.t)>=0) continue;
            bool visible=true;
            for (auto a:keys) if ((R*cv::Vec3d(a)+p.t)[2]<=0) visible=false;
            if (!visible) continue;
            p.rms=cv::norm(project(c,p),uv)/std::sqrt(7.);
            if (!std::isfinite(p.rms) || p.rms>std::max(2.,.03*width)) continue;
            double cost=p.rms;
            if (previous) {
                cv::Matx33d last;
                cv::Rodrigues(previous->r,last);
                cv::Vec3d delta;
                cv::Rodrigues(R*last.t(),delta);
                cost+=std::min(.5,cv::norm(delta));
            }
            if (cost<score) { best=p; score=cost; }
        }
    } catch (const cv::Exception&) { return {}; }
    return best;
}
}
