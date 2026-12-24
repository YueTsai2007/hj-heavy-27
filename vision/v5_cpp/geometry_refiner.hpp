#pragma once
#include "station.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

namespace v5 {

// Output-only CAD correction. The EKF history always retains the original
// pose, so a scale correction cannot change subsequent tracking crops.
class GeometryRefiner {
    std::deque<cv::Vec3d> history;
    double logScale = 0;
    bool initialized = false;

    static double median(std::vector<double> v) {
        std::sort(v.begin(),v.end());
        return .5*(v[v.size()/2]+v[(v.size()-1)/2]);
    }

    // Long baselines are less sensitive to corner noise and translation.
    static std::optional<double> ratio(const Pixels& a, const Pixels& b, double span) {
        std::vector<double> votes;
        if (a.size()!=b.size() || a.size()<4) return {};
        for (size_t i=0;i<a.size();++i) {
            for (size_t j=0;j<i;++j) {
                double length=cv::norm(b[i]-b[j]);
                if (length<.55*span) continue;
                double value=cv::norm(a[i]-a[j])/length;
                if (std::isfinite(value)) votes.push_back(value);
            }
        }
        if (votes.size()<4) return {};
        double scale=median(votes);
        for (double& x:votes) x=std::abs(x-scale);
        if (scale<.75 || scale>1.45 || median(votes)>.10*scale) return {};
        return scale;
    }

public:
    void reset() { *this=GeometryRefiner{}; }

    Pose step(const Station& st, const Camera& c, const Pose& base, bool approx,
              const Pixels& detector, const Pixels& roi,
              const std::map<int,InlayCenter>& slots) {
        if (detector.size()!=7 || roi.size()!=7) {
            reset();
            return base;
        }
        history.push_back(base.t);
        if (history.size()>5) history.pop_front();
        auto delta=base.t-history.front();
        if (!approx && (history.size()<3 || -delta[2]<=1.6*std::hypot(delta[0],delta[1])))
            return base;

        std::vector<cv::Point3d> model;
        Pixels measured;
        for (const auto& [id,obs]:slots) {
            if (id<1 || id>6 || obs.conf<.35) continue;
            model.emplace_back(st.centers[id-1]);
            measured.push_back(obs.uv);
        }
        auto front=st.project(c,base);
        const double span=cv::norm(front[0]-front[3]);
        if (span<30 || model.size()<4) {
            initialized=false;
            return base;
        }
        Pose out=base;
        if (approx) {
            Pixels projected;
            cv::projectPoints(model,base.r,base.t,c.K,c.distortion,projected);
            auto back=ratio(measured,projected,span);
            auto face=ratio(roi,front,span);
            if (!back || !face || std::abs(*back-*face)>.20) {
                initialized=false;
                return base;
            }
            // Scale on the rear plane must account for its offset in depth.
            cv::Matx33d R;
            cv::Rodrigues(base.r,R);
            double dz=0;
            for (auto point:model) dz+=(R*cv::Vec3d(point))[2]/model.size();
            double rearDepth=(base.t[2]+dz)/back.value()-dz;
            if (rearDepth<=0) return base;
            double obs=.5*(std::log(*face)+std::log(base.t[2]/rearDepth));
            logScale=initialized ? .55*logScale+.45*obs : obs;
            initialized=true;
            out.t*=std::exp(-logScale);
            return out;
        }

        // Near frontal incidence, the seven planar points alone poorly
        // constrain tilt. Fit both planes, discard the nuisance translation.
        model.insert(model.end(),st.keys.begin(),st.keys.end());
        measured.insert(measured.end(),detector.begin(),detector.end());
        cv::Vec3d r=base.r,t=base.t;
        if (!cv::solvePnP(model,measured,c.K,c.distortion,r,t,true,cv::SOLVEPNP_ITERATIVE))
            return base;
        cv::Matx33d R;
        cv::Rodrigues(r,R);
        if (!(R(2,2)<-std::cos(20*CV_PI/180)) || std::abs(t[2]/base.t[2]-1)>.08)
            return base;
        Pixels fit;
        cv::projectPoints(model,r,t,c.K,c.distortion,fit);
        if (!(cv::norm(fit,measured)/std::sqrt(model.size())<.03*span))
            return base;
        // Use the joint solution for bearing and tilt only. The EKF retains
        // range authority, even if the joint fit has a different scale.
        const auto ray=t*(base.t[2]/t[2]);
        if (cv::norm(ray-base.t)>.10*cv::norm(st.keys[0]-st.keys[3])) return base;
        double lateral=std::hypot(delta[0],delta[1]);
        double weight=std::clamp((-delta[2]-1.6*lateral)/std::max(1.,.35*(-delta[2])),0.,1.);
        cv::Matx33d old,update;
        cv::Vec3d dr;
        cv::Rodrigues(base.r,old);
        cv::Rodrigues(R*old.t(),dr);
        // Ignore corrections within the normal angular noise of the
        // coarse detector. Ramp in the joint fit over the next two degrees.
        weight*=std::clamp((cv::norm(dr)*180/CV_PI-2.)/2.,0.,1.);
        if (weight<=0) return base;
        cv::Rodrigues(weight*dr,update);
        cv::Rodrigues(update*old,out.r);
        out.t+=weight*(ray-base.t);
        return out;
    }
};
}
